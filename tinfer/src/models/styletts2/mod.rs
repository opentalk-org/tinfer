use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use super::base::{Model, Progress, Recording, SessionSpec, StepInput, StepOutput, TextInput, Token, TokenizeInput, Unit, VoiceFiles};
use crate::gpu::ops::MAX_ITEMS;
use crate::gpu::{Context, RowPool};
use crate::{Device, Error, ModelConfig, ModelInfo, Result};

mod controls;
mod manifest;
mod native;
mod postprocessing;
mod preprocessing;
mod session;
mod text;
mod tokens;
mod utterance;
mod voice;

#[cfg(test)]
mod tests;

use manifest::Manifest;
use native::{Decoder, EncoderRunner, FEATURES, Network, SAMPLES_PER_FRAME, WINDOW_CORE, WindowInput};
use preprocessing::{EncoderBatch, MAX_TOKENS, MAX_UNIT_TOKENS, StartItem, diffusion_schedule, parse_settings, prepare, validate_settings};
use session::{Active, Session, Window};
use tokens::{TextSettings, Tokenizer};
use utterance::{Carry, PHASES, STYLE_HALF, Utterance};
use voice::Voice;

/// Token rows per page of the feature pool, 75 MB: the pool grows by pages as streams need
/// rows, as far as device memory allows.
const PAGE_ROWS: usize = 1 << 14;

struct StyleTts2 {
    info: ModelInfo,
    voices: VoiceFiles,
    voice_tool: Vec<String>,
    manifest: Manifest,
    /// Every listed voice, read when the model loads or the voice is added.
    voice_cache: Mutex<HashMap<String, Voice>>,
    tokenizer: Tokenizer,
    sessions: Mutex<HashMap<u64, Session>>,
    // The arenas and graphs below are dropped before the pool and weights they point into.
    decoder: Mutex<Decoder>,
    encoder: Mutex<EncoderRunner>,
    features: RowPool,
    network: Network,
    max_batch: usize,
}

pub fn load(config: &ModelConfig) -> Result<Arc<dyn Model>> {
    let device = match config.device {
        Device::Cpu => return Err(Error::Validation("StyleTTS2 runs only on CUDA devices".into())),
        Device::Auto => 0,
        Device::Cuda(index) => index as usize,
    };
    if config.max_batch > MAX_ITEMS {
        return Err(Error::Validation(format!("StyleTTS2 max_batch must be at most {MAX_ITEMS}")));
    }
    validate_settings(&config.settings)?;
    let manifest = Manifest::load(&config.path)?;
    // The phonemizer forks its workers, so it starts before CUDA grows this process.
    let tokenizer = Tokenizer::new(&manifest.symbols, &manifest.supported_languages)?;
    let context = Context::primary(device)?;
    let network = Network::load(context, &config.path.join("native/weights.safetensors"))?;
    let features = RowPool::new(context, FEATURES, PAGE_ROWS)?;
    // The first page is allocated now rather than in the first request's step.
    assert!(features.capacity(MAX_UNIT_TOKENS + 1, config.max_batch) >= config.max_batch, "the device holds one full batch of features");
    let largest = EncoderBatch::largest(config.max_batch);
    let targets = vec![0; config.max_batch];
    let mut encoder = EncoderRunner::new(&network.encoder, context, features.table(), &largest.input(&targets))?;
    let defaults = config.settings.as_object().expect("validated model settings are an object");
    let schedule = diffusion_schedule(parse_settings(defaults)?.diffusion_steps);
    encoder.capture_ahead(&network.encoder, config.max_batch, MAX_TOKENS, &schedule)?;
    let decoder = Decoder::new(&network, context, features.table(), config.max_batch)?;
    let voices = VoiceFiles::scan(&config.path.join("voices"))?;
    let voice_cache = voices.all().into_iter().map(|(name, path)| Ok((name, Voice::read(&path)?))).collect::<Result<HashMap<_, _>>>()?;
    Ok(Arc::new(StyleTts2 {
        info: ModelInfo {
            model_id: config.id.clone(),
            supported_languages: manifest.supported_languages.clone(),
            default_language: manifest.default_language.clone(),
            sample_rate: manifest.sample_rate,
            features: controls::DECLARED.to_vec(),
            styles: Vec::new(),
            actions: Vec::new(),
        },
        voices,
        voice_tool: config.voice_tool.clone(),
        tokenizer,
        manifest,
        voice_cache: Mutex::new(voice_cache),
        sessions: Mutex::new(HashMap::new()),
        decoder: Mutex::new(decoder),
        encoder: Mutex::new(encoder),
        features,
        network,
        max_batch: config.max_batch,
    }))
}

impl Model for StyleTts2 {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> Vec<String> {
        self.voices.names()
    }

    fn add_voice(&self, name: &str, recording: &Recording) -> Result<()> {
        let path = self.voices.make(name, &self.voice_tool, recording)?;
        let voice = Voice::read(&path)?;
        self.voice_cache.lock().expect("StyleTTS2 voice cache lock poisoned").insert(name.to_owned(), voice);
        self.voices.list(name, path);
        Ok(())
    }

    fn remove_voice(&self, name: &str) -> Result<()> {
        self.voices.remove(name)?;
        self.voice_cache.lock().expect("StyleTTS2 voice cache lock poisoned").remove(name);
        Ok(())
    }

    fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }

    fn text_input(&self) -> TextInput {
        TextInput::Sentences
    }

    fn fixed_settings(&self) -> &'static [&'static str] {
        &[]
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let params = parse_settings(spec.settings)?;
        let settings = TextSettings { phonemized: params.phonemized, normalization: params.apply_text_normalization.clone() };
        self.tokenizer.open(stream, settings);
        let session = Session { params, alignment: spec.alignment, previous_style: None, pending: VecDeque::new(), active: None, carry: None };
        self.sessions.lock().expect("StyleTTS2 session lock poisoned").insert(stream, session);
        Ok(())
    }

    fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>> {
        let tokenized = self.tokenizer.tokenize(inputs).into_iter().zip(inputs);
        tokenized.map(|(tokens, input)| tokens.and_then(|tokens| controls::check_duration(&input.scope.controls, tokens.len()).map(|()| tokens))).collect()
    }

    fn max_tokens(&self) -> usize {
        MAX_UNIT_TOKENS
    }

    /// Units whose features fit in the pool now; with the leading pad token, a unit takes at
    /// most `MAX_UNIT_TOKENS + 1` rows.
    fn capacity(&self) -> usize {
        self.features.capacity(MAX_UNIT_TOKENS + 1, self.max_batch)
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>> {
        let mut sessions = self.take(batch)?;
        let result = self.render(&mut sessions);
        let mut shared = self.sessions.lock().expect("StyleTTS2 session lock poisoned");
        shared.extend(batch.iter().map(|input| input.stream).zip(sessions));
        result
    }

    fn close(&self, stream: u64) -> Result<()> {
        self.tokenizer.close(stream);
        self.sessions.lock().expect("StyleTTS2 session lock poisoned").remove(&stream);
        Ok(())
    }
}

impl StyleTts2 {
    /// Moves the batch's sessions out of the shared map so the GPU runs without holding its lock.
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

    /// Starts idle sessions on their next unit while rendering one window for every session
    /// already started: the encoder and the decoder have their own streams, so the starts'
    /// encoder runs beside the decoder rather than delaying it. The started sessions then render
    /// their first window in the same step, so a unit's first audio waits for no other step.
    fn render(&self, sessions: &mut [Session]) -> Result<Vec<StepOutput>> {
        let mut groups = BTreeMap::<usize, Vec<(usize, &mut Session)>>::new();
        let mut continuing = Vec::new();
        for (index, session) in sessions.iter_mut().enumerate() {
            match session.active {
                None => groups.entry(session.params.diffusion_steps).or_default().push((index, session)),
                Some(_) => continuing.push((index, session)),
            }
        }
        let (started, continued) = std::thread::scope(|scope| {
            let starts = scope.spawn(|| groups.into_values().map(|group| self.start(group)).collect::<Result<Vec<_>>>());
            let continued = self.continue_windows(continuing);
            (starts.join().expect("the start thread does not panic"), continued)
        });
        let started = started?.into_iter().flatten().map(|(index, _)| index).collect::<Vec<_>>();
        let continued = continued?;
        let fresh = sessions.iter_mut().enumerate().filter(|(index, _)| started.contains(index)).collect::<Vec<_>>();
        let mut outputs = self.continue_windows(fresh)?.into_iter().chain(continued).collect::<Vec<_>>();
        outputs.sort_by_key(|(index, _)| *index);
        Ok(outputs.into_iter().map(|(_, output)| output).collect())
    }

    /// Runs the encoder over each idle session's next unit, ready for its first window.
    fn start(&self, mut sessions: Vec<(usize, &mut Session)>) -> Result<Vec<(usize, StepOutput)>> {
        let units = sessions
            .iter_mut()
            .map(|(_, session)| session.pending.pop_front().ok_or_else(|| Error::Inference("StyleTTS2 step has no unit".into())))
            .collect::<Result<Vec<Unit>>>()?;
        let items = sessions
            .iter()
            .zip(&units)
            .map(|((_, session), unit)| StartItem {
                tokens: &unit.tokens,
                text: &unit.text,
                voice: &unit.scope.voice,
                controls: &unit.scope.controls,
                params: &session.params,
                previous_style: session::continuing_style(&session.previous_style, &unit.scope.voice),
            })
            .collect::<Vec<_>>();
        let prepared = prepare(&items, &self.tokenizer.vocabulary, &self.voice_cache)?;
        let rows = prepared.encoder.lengths.iter().map(|tokens| self.features.allocate(*tokens as usize)).collect::<Vec<_>>();
        let targets = rows.iter().map(|rows| rows.start as i32).collect::<Vec<_>>();
        let encoded =
            self.encoder.lock().expect("StyleTTS2 encoder lock poisoned").run(&self.network.encoder, &prepared.encoder.input(&targets))?;
        let half = STYLE_HALF;
        Ok(sessions
            .into_iter()
            .zip(units)
            .zip(prepared.texts)
            .zip(rows)
            .enumerate()
            .map(|(item, ((((index, session), unit), text), rows))| {
                let durations = controls::unit_frames(&encoded.durations[item], prepared.speeds[item], &unit.scope.controls);
                let style = encoded.style[item * half..][..half].to_vec();
                let reference = encoded.reference[item * half..][..half].to_vec();
                let carry = session.carry.take().unwrap_or_else(|| Carry::first(prepared.seeds[item]));
                let pitch = controls::pitch_factor(&unit.scope.controls);
                let utterance = Utterance::new(rows, &durations, style.clone(), reference.clone(), pitch, carry);
                session.previous_style = Some((unit.scope.voice.clone(), [reference, style].concat()));
                let output = StepOutput { audio: Vec::new(), alignment: None, unit: unit.id, progress: Progress::Rendering };
                session.active = Some(Active { unit, text, durations, utterance });
                (index, output)
            })
            .collect())
    }

    /// Renders the next window of every started session in one decoder batch.
    fn continue_windows(&self, mut sessions: Vec<(usize, &mut Session)>) -> Result<Vec<(usize, StepOutput)>> {
        if sessions.is_empty() {
            return Ok(Vec::new());
        }
        let utterances = sessions
            .iter()
            .map(|(_, session)| &session.active.as_ref().expect("continued sessions have an active unit").utterance)
            .collect::<Vec<_>>();
        let windows = utterances.iter().map(|utterance| utterance.window()).collect::<Vec<_>>();
        let rows = windows.iter().flat_map(|window| window.rows.iter().copied()).collect::<Vec<_>>();
        let style = utterances.iter().flat_map(|utterance| utterance.style.iter().copied()).collect::<Vec<_>>();
        let reference = utterances.iter().flat_map(|utterance| utterance.reference.iter().copied()).collect::<Vec<_>>();
        let phase = utterances.iter().flat_map(|utterance| utterance.carry.phase).collect::<Vec<_>>();
        let cores = windows.iter().flat_map(|window| window.core).collect::<Vec<_>>();
        let pitch = utterances.iter().map(|utterance| utterance.pitch).collect::<Vec<_>>();
        let seeds = windows.iter().map(|window| window.seed).collect::<Vec<_>>();
        let input = WindowInput { batch: sessions.len(), rows: &rows, style: &style, reference: &reference, cores: &cores, pitch: &pitch, phase: &phase, seeds: &seeds };
        let output = self.decoder.lock().expect("StyleTTS2 decoder lock poisoned").run(&input)?;
        Ok(sessions
            .iter_mut()
            .enumerate()
            .map(|(item, (index, session))| {
                let utterance = &mut session.active.as_mut().expect("checked above").utterance;
                let (start, count, complete) = (utterance.cursor, utterance.next_count(), utterance.completes());
                utterance.carry.phase.copy_from_slice(&output.phase[item * PHASES..][..PHASES]);
                utterance.cursor += count;
                let window = Window {
                    audio: output.audio[item * WINDOW_CORE * SAMPLES_PER_FRAME..][..count * SAMPLES_PER_FRAME].to_vec(),
                    start_frame: start as u64,
                    frame_count: count as u64,
                    complete,
                };
                (*index, session::window_output(session, window))
            })
            .collect())
    }
}
