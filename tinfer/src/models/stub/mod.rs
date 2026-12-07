use std::collections::{HashMap, VecDeque};
use std::fs;
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use super::base::native::{Handle, ffi, tensor};
use super::base::{Model, Progress, SessionSpec, StepInput, StepOutput, TextInput, Unit};
use crate::{Alignment, AlignmentItem, AlignmentType, Error, ModelConfig, ModelInfo, Result};

#[derive(Deserialize)]
struct Id {
    id: String,
}

#[derive(Deserialize)]
struct Manifest {
    sample_rate: u32,
    language: String,
    languages: Vec<Id>,
    voices: Vec<Id>,
}

/// Per-stream settings; unknown keys are accepted because frontends forward their own fields.
#[derive(Deserialize)]
struct Settings {
    /// Characters rendered per step; all remaining characters when absent.
    characters_per_call: Option<usize>,
}

struct Pending {
    unit: Unit,
    rendered: usize,
}

struct Session {
    alignment: AlignmentType,
    characters_per_call: Option<usize>,
    pending: VecDeque<Pending>,
    /// The last step said no more text follows; an incremental stub renders its last unit only then.
    ended: bool,
}

struct Stub {
    info: ModelInfo,
    voices: Vec<String>,
    sample_rate: u32,
    text_input: TextInput,
    sessions: Mutex<HashMap<u64, Session>>,
    native: Handle,
}

pub fn load(config: &ModelConfig, text_input: TextInput) -> Result<Arc<dyn Model>> {
    let source = fs::read_to_string(config.path.join("manifest.toml")).map_err(|error| Error::Validation(error.to_string()))?;
    let manifest: Manifest = toml::from_str(&source).map_err(|error| Error::Validation(format!("invalid stub manifest: {error}")))?;
    if manifest.sample_rate == 0
        || !manifest.languages.iter().any(|language| language.id == manifest.language)
        || manifest.voices.is_empty()
    {
        return Err(Error::Validation("invalid stub manifest".into()));
    }
    let model_id = config.id.clone();
    let native = Handle::stub()?;
    Ok(Arc::new(Stub {
        info: ModelInfo {
            model_id: model_id.clone(),
            supported_languages: manifest.languages.into_iter().map(|language| language.id).collect(),
            default_language: manifest.language,
            sample_rate: manifest.sample_rate,
            features: Vec::new(),
        },
        voices: manifest.voices.into_iter().map(|voice| voice.id).collect(),
        sample_rate: manifest.sample_rate,
        text_input,
        sessions: Mutex::new(HashMap::new()),
        native,
    }))
}

impl Model for Stub {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> &[String] {
        &self.voices
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn text_input(&self) -> TextInput {
        self.text_input
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let settings: Settings = serde_json::from_value(serde_json::Value::Object(spec.settings.clone()))
            .map_err(|error| Error::Validation(format!("invalid stub settings: {error}")))?;
        let session = Session {
            alignment: spec.alignment,
            characters_per_call: settings.characters_per_call,
            pending: VecDeque::new(),
            ended: false,
        };
        self.sessions.lock().expect("stub session lock poisoned").insert(stream, session);
        Ok(())
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>> {
        let mut sessions = self.sessions.lock().expect("stub session lock poisoned");
        let mut values = Vec::new();
        let mut offsets = vec![0];
        let mut ranges = Vec::with_capacity(batch.len());
        for input in batch {
            let session = sessions.get_mut(&input.stream).ok_or_else(|| Error::Inference("stub stream is not open".into()))?;
            session.ended = input.end_of_input || (session.ended && input.units.is_empty());
            session.pending.extend(input.units.iter().cloned().map(|unit| Pending { unit, rendered: 0 }));
            let reads_ahead = self.text_input == TextInput::Incremental && session.pending.len() == 1 && !session.ended;
            let limit = if reads_ahead { 0 } else { session.characters_per_call.unwrap_or(usize::MAX) };
            let front = session.pending.front().ok_or_else(|| Error::Inference("stub step has no unfinished unit".into()))?;
            let characters = front.unit.text.chars().skip(front.rendered).take(limit).collect::<Vec<_>>();
            let end = front.rendered + characters.len();
            values.extend(characters.into_iter().map(|character| i64::from(u32::from(character))));
            offsets.push(u32::try_from(values.len()).map_err(|_| Error::Validation("native batch contains too many characters".into()))?);
            ranges.push((front.rendered, end, reads_ahead));
        }
        let (offsets, audio) = self.render(&values, &offsets)?;
        batch
            .iter()
            .zip(ranges)
            .enumerate()
            .map(|(index, (input, (start, end, reads_ahead)))| {
                let session = sessions.get_mut(&input.stream).expect("stream was found above");
                let front = session.pending.front_mut().expect("stream has an unfinished unit");
                front.rendered = end;
                let progress = match (reads_ahead, end == front.unit.text.chars().count()) {
                    (true, _) => Progress::NeedsInput,
                    (false, true) => Progress::Finished,
                    (false, false) => Progress::Rendering,
                };
                // Each later voice is quieter, so tests can tell which voice rendered a unit.
                let voice = self.voices.iter().position(|voice| *voice == front.unit.scope.voice).expect("engine validates voices");
                let gain = 1.0 / (voice + 1) as f32;
                let output = StepOutput {
                    audio: audio[offsets[index] as usize..offsets[index + 1] as usize].iter().map(|sample| sample * gain).collect(),
                    alignment: (!reads_ahead).then(|| alignment(session.alignment, &front.unit.text, start, end)).flatten(),
                    unit: front.unit.id,
                    progress,
                };
                if progress == Progress::Finished {
                    session.pending.pop_front();
                }
                Ok(output)
            })
            .collect()
    }

    fn close(&self, stream: u64) -> Result<()> {
        self.sessions.lock().expect("stub session lock poisoned").remove(&stream);
        Ok(())
    }
}

impl Stub {
    /// Returns per-item sample offsets and the concatenated native audio.
    fn render(&self, values: &[i64], offsets: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        let value_bytes = values.iter().flat_map(|value| value.to_ne_bytes()).collect();
        let offset_bytes = offsets.iter().flat_map(|offset| offset.to_ne_bytes()).collect();
        let mut native = self.native.generate(vec![
            tensor("tokens", ffi::DType::I64, vec![values.len() as i64], value_bytes),
            tensor("offsets", ffi::DType::I32, vec![offsets.len() as i64], offset_bytes),
        ])?;
        let offsets =
            native.pop().filter(|value| value.name == "offsets").ok_or_else(|| Error::Inference("native stub omitted offsets".into()))?;
        let audio =
            native.pop().filter(|value| value.name == "audio").ok_or_else(|| Error::Inference("native stub omitted audio".into()))?;
        let offsets =
            offsets.data.chunks_exact(4).map(|bytes| u32::from_ne_bytes(bytes.try_into().expect("four-byte chunk"))).collect::<Vec<_>>();
        let audio =
            audio.data.chunks_exact(4).map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("four-byte chunk"))).collect::<Vec<_>>();
        Ok((offsets, audio))
    }
}

fn alignment(kind: AlignmentType, text: &str, start: usize, end: usize) -> Option<Alignment> {
    (kind != AlignmentType::None).then(|| Alignment {
        kind,
        items: text
            .char_indices()
            .enumerate()
            .filter(|(index, _)| *index >= start && *index < end)
            .map(|(_, (offset, character))| AlignmentItem {
                item: character.to_string(),
                span: offset..offset + character.len_utf8(),
                start_ms: 0,
                end_ms: 1,
            })
            .collect(),
    })
}
