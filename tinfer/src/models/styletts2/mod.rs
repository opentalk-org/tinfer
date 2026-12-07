use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use super::base::native::{Handle, ffi, tensor};
use super::base::{Model, Progress, SessionSpec, StepInput, StepOutput, TextInput, Unit};
use crate::{Backend, Device, Error, ModelConfig, ModelInfo, Result};
use espeak_align_core::Engine;

mod manifest;
mod postprocessing;
mod preprocessing;
mod session;
mod text;

#[cfg(test)]
mod tests;

use manifest::Manifest;
use preprocessing::{StartItem, bytes, parse_settings, prepare, validate_settings};
use session::{Active, Session};

/// Native operation codes understood by the StyleTTS2 C++ pipeline.
const START: i32 = 0;
const CONTINUE: i32 = 1;
const CLOSE: i32 = 2;

struct StyleTts2 {
    info: ModelInfo,
    voices: Vec<String>,
    manifest: Manifest,
    voice_cache: Mutex<HashMap<String, Vec<f32>>>,
    phonemizers: Mutex<HashMap<String, Engine>>,
    sessions: Mutex<HashMap<u64, Session>>,
    native: Handle,
}

pub fn load(config: &ModelConfig) -> Result<Arc<dyn Model>> {
    if config.backend == Backend::Tensorrt && config.device == Device::Cpu {
        return Err(Error::Validation("StyleTTS2 TensorRT requires a CUDA device".into()));
    }
    validate_settings(&config.settings)?;
    let manifest = Manifest::load(&config.path)?;
    let device = match config.device {
        Device::Cpu => -1,
        Device::Cuda(index) => i32::try_from(index).map_err(|_| Error::Validation("CUDA device index exceeds native range".into()))?,
        Device::Auto if config.backend == Backend::Tensorrt || cfg!(feature = "onnx-cuda") => 0,
        Device::Auto => -1,
    };
    let backend = match config.backend {
        Backend::Onnx => 0,
        Backend::Tensorrt => 1,
    };
    let native = Handle::styletts2(
        config.path.to_str().ok_or_else(|| Error::Validation("StyleTTS2 path must be UTF-8".into()))?,
        &manifest.architecture_id,
        backend,
        device,
        i32::try_from(config.max_batch).map_err(|_| Error::Validation("StyleTTS2 max_batch exceeds native range".into()))?,
    )?;
    let voices = manifest.voices.keys().cloned().collect();
    Ok(Arc::new(StyleTts2 {
        info: ModelInfo {
            model_id: config.id.clone(),
            supported_languages: manifest.supported_languages.clone(),
            default_language: manifest.default_language.clone(),
            sample_rate: manifest.sample_rate,
            features: Vec::new(),
        },
        voices,
        manifest,
        voice_cache: Mutex::new(HashMap::new()),
        phonemizers: Mutex::new(HashMap::new()),
        sessions: Mutex::new(HashMap::new()),
        native,
    }))
}

impl Model for StyleTts2 {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> &[String] {
        &self.voices
    }

    fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }

    fn text_input(&self) -> TextInput {
        TextInput::Sentences
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let session = Session {
            params: parse_settings(spec.settings)?,
            alignment: spec.alignment,
            previous_style: None,
            pending: VecDeque::new(),
            active: None,
        };
        self.sessions.lock().expect("StyleTTS2 session lock poisoned").insert(stream, session);
        Ok(())
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>> {
        let mut sessions = self.take(batch)?;
        let result = self.render(batch, &mut sessions);
        let mut shared = self.sessions.lock().expect("StyleTTS2 session lock poisoned");
        shared.extend(batch.iter().map(|input| input.stream).zip(sessions));
        result
    }

    fn close(&self, stream: u64) -> Result<()> {
        self.sessions.lock().expect("StyleTTS2 session lock poisoned").remove(&stream);
        self.native.generate(vec![operation(CLOSE), stream_ids(&[stream])])?;
        Ok(())
    }
}

impl StyleTts2 {
    /// Moves the batch's sessions out of the shared map so native calls run without holding its lock.
    fn take(&self, batch: &[StepInput]) -> Result<Vec<Session>> {
        let mut shared = self.sessions.lock().expect("StyleTTS2 session lock poisoned");
        if let Some(input) = batch.iter().find(|input| !shared.contains_key(&input.stream)) {
            return Err(Error::Inference(format!("StyleTTS2 stream {} is not open", input.stream)));
        }
        Ok(batch
            .iter()
            .map(|input| {
                let mut session = shared.remove(&input.stream).expect("presence was checked above");
                session.pending.extend(input.units.iter().cloned());
                session
            })
            .collect())
    }

    /// Starts idle sessions on their next unit, then renders one window for every session already started.
    fn render(&self, batch: &[StepInput], sessions: &mut [Session]) -> Result<Vec<StepOutput>> {
        let mut outputs = (0..batch.len()).map(|_| None).collect::<Vec<Option<StepOutput>>>();
        let mut groups = BTreeMap::<(usize, u32), Vec<usize>>::new();
        for (index, session) in sessions.iter().enumerate().filter(|(_, session)| session.active.is_none()) {
            groups.entry((session.params.diffusion_steps, session.params.embedding_scale.to_bits())).or_default().push(index);
        }
        for indexes in groups.into_values() {
            for (index, output) in self.start(batch, sessions, &indexes)? {
                outputs[index] = Some(output);
            }
        }
        let continuing = (0..batch.len()).filter(|index| outputs[*index].is_none()).collect::<Vec<_>>();
        if !continuing.is_empty() {
            let streams = continuing.iter().map(|index| batch[*index].stream).collect::<Vec<_>>();
            let tensors = self.native.generate(vec![operation(CONTINUE), stream_ids(&streams)])?;
            for (index, window) in continuing.iter().zip(session::continued(continuing.len(), &tensors)?) {
                outputs[*index] = Some(session::window_output(&mut sessions[*index], window));
            }
        }
        Ok(outputs.into_iter().map(|output| output.expect("every session started or continued")).collect())
    }

    fn start(&self, batch: &[StepInput], sessions: &mut [Session], indexes: &[usize]) -> Result<Vec<(usize, StepOutput)>> {
        let units = indexes
            .iter()
            .map(|index| sessions[*index].pending.pop_front().ok_or_else(|| Error::Inference("StyleTTS2 step has no unit".into())))
            .collect::<Result<Vec<Unit>>>()?;
        let items = indexes
            .iter()
            .zip(&units)
            .map(|(index, unit)| {
                let session = &sessions[*index];
                StartItem {
                    text: &unit.text,
                    voice: &unit.scope.voice,
                    language: &unit.scope.language,
                    params: &session.params,
                    previous_style: session::continuing_style(&session.previous_style, &unit.scope.voice),
                }
            })
            .collect::<Vec<_>>();
        let streams = indexes.iter().map(|index| batch[*index].stream).collect::<Vec<_>>();
        let prepared = prepare(&items, operation(START), stream_ids(&streams), &self.manifest, &self.voice_cache, &self.phonemizers)?;
        let tensors = self.native.generate(prepared.tensors)?;
        let started = session::started(units.len(), &tensors)?;
        Ok(indexes
            .iter()
            .zip(units)
            .zip(prepared.texts)
            .zip(started)
            .map(|(((index, unit), text), started)| {
                let session = &mut sessions[*index];
                let output = StepOutput { audio: Vec::new(), alignment: None, unit: unit.id, progress: Progress::Rendering };
                session.previous_style = Some((unit.scope.voice.clone(), started.style));
                session.active = Some(Active { unit, text, durations: started.durations });
                (*index, output)
            })
            .collect())
    }
}

fn operation(code: i32) -> ffi::Tensor {
    tensor("operation", ffi::DType::I32, vec![1], bytes(&[code]))
}

fn stream_ids(streams: &[u64]) -> ffi::Tensor {
    let ids = streams.iter().map(|stream| *stream as i64).collect::<Vec<_>>();
    tensor("stream_ids", ffi::DType::I64, vec![ids.len() as i64], bytes(&ids))
}
