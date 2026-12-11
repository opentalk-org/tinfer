//! A text-to-speech language model over delayed codec codes. A request continues a voice's
//! prefix, a reference recording's transcript and codes, with its text and then generates rows
//! of codes, 40 ms of audio a row, which the codec decodes as they come.
//!
//! Text may carry control tags, `<|category:tag|>`. With `tag_guidance` other than 1 a tagged
//! unit runs twice, with and without its tags, and samples from how the two differ.
//!
//! The model generates on a thread of its own, turn after turn for every stream at once;
//! a step hands it new text and returns the audio that is ready.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::base::{AdapterFiles, Model, Progress, Recording, Rescan, SessionSpec, StepInput, StepOutput, TextInput, Token, TokenizeInput, VoiceFiles};
use crate::gpu::Context;
use crate::markup::Feature;
use crate::{AlignmentType, Device, Error, ModelConfig, ModelInfo, Result};

mod admit;
mod align;
mod carry;
mod flow;
mod lanes;
mod manifest;
mod native;
mod room;
mod serve;
mod settings;
mod shared;
mod tags;
mod take;
mod tokens;
mod voices;

use flow::{Flow, Next};
use manifest::Manifest;
use native::{MATRICES, Network, PointerHead};
use serve::Serve;
use settings::{Params, parse_settings};
use shared::{Command, Shared};
use tokens::Vocabulary;

/// Text tokens one unit holds, beside the two that frame it.
const MAX_UNIT_TOKENS: usize = 598;
/// How long a step waits for audio before it returns without any, so that new streams and
/// new text reach the loop soon.
const PATIENCE: Duration = Duration::from_millis(2);
/// The least a paused passage goes on ahead of its audio's end.
const LEAD_FLOOR: Duration = Duration::from_millis(150);

struct Session {
    params: Params,
    /// The adapter the stream asked for as the model's variant.
    adapter: Option<String>,
    alignment: AlignmentType,
    seed: u64,
    flow: Flow,
}

struct CodecLm {
    info: ModelInfo,
    voices: VoiceFiles,
    adapters: AdapterFiles,
    /// The inputs and outputs of the matrices an adapter adds to, and the largest rank one
    /// may have: what an uploaded adapter is checked against.
    shapes: [(usize, usize); MATRICES],
    adapter_rank: usize,
    voice_tool: Vec<String>,
    manifest: Manifest,
    vocabulary: Vocabulary,
    /// Whether the export has the head that times words.
    timed: bool,
    sessions: Mutex<HashMap<u64, Session>>,
    /// Streams with a take in the loop.
    running: AtomicUsize,
    /// Microseconds before its audio runs out that a paused passage goes on: what going on
    /// took lately and a quarter more, since it takes longer the more streams generate.
    lead: AtomicU64,
    max_batch: usize,
    shared: Arc<Shared>,
    serve: Option<JoinHandle<()>>,
}

pub fn load(config: &ModelConfig) -> Result<Arc<dyn Model>> {
    let device = match config.device {
        Device::Cpu => return Err(Error::Validation("codeclm runs only on CUDA devices".into())),
        Device::Auto => 0,
        Device::Cuda(index) => index as usize,
    };
    let params = parse_settings(config.settings.as_object().expect("validated model settings are an object"))?;
    let manifest = Manifest::load(&config.path)?;
    let vocabulary = Vocabulary::load(&config.path.join("tokenizer.json"))?;
    let context = Context::primary(device)?;
    let network = Network::load(context, &config.path.join("native/weights.safetensors"))?;
    let shapes = network.shapes();
    let head = PointerHead::load(context, &config.path.join("native/alignment.safetensors"))?;
    let timed = head.is_some();
    let shared = Arc::new(Shared::default());
    // A unit holds two slots when its tags are guided.
    let adapters = (params.adapter_rank, (f64::from(params.adapter_gb) * 1e9) as usize);
    let serve = Serve::new(context, network, head, vocabulary.frame()?, 2 * config.max_batch, (f64::from(params.cache_gb) * 1e9) as usize, params.cached_voices, adapters, shared.clone())?;
    let watched = shared.clone();
    let serve = std::thread::Builder::new().name("codeclm-serve".into()).spawn(move || watched.guard(|| serve.run())).map_err(|error| Error::Inference(error.to_string()))?;
    let voices = VoiceFiles::scan(&config.path.join("voices"))?;
    let adapters = AdapterFiles::scan(&config.path.join("adapters"))?;
    shared.send(voices::preloads(&voices, &adapters, &shapes, params.adapter_rank)?);
    Ok(Arc::new(CodecLm {
        info: ModelInfo {
            model_id: config.id.clone(),
            supported_languages: manifest.supported_languages.clone(),
            default_language: manifest.default_language.clone(),
            sample_rate: manifest.sample_rate,
            features: vec![Feature::Style, Feature::Action, Feature::Rate, Feature::Pitch],
            styles: vocabulary.styles.keys().cloned().collect(),
            actions: vocabulary.actions.keys().cloned().collect(),
        },
        voices,
        adapters,
        shapes,
        adapter_rank: params.adapter_rank,
        voice_tool: config.voice_tool.clone(),
        manifest,
        vocabulary,
        timed,
        sessions: Mutex::new(HashMap::new()),
        running: AtomicUsize::new(0),
        lead: AtomicU64::new(LEAD_FLOOR.as_micros() as u64),
        max_batch: config.max_batch,
        shared,
        serve: Some(serve),
    }))
}

impl Drop for CodecLm {
    fn drop(&mut self) {
        self.shared.stop();
        self.serve.take().expect("the serve thread runs until the model drops").join().expect("codeclm serve thread panicked");
    }
}

impl CodecLm {
    /// Notes that a passage's audio came `took` after it went on. The lead follows the
    /// slowest of late at once and eases back a sixteenth of the way to its floor each time.
    fn took(&self, took: Duration) {
        let floor = LEAD_FLOOR.as_micros() as u64;
        let _ = self.lead.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |lead| {
            Some((took.as_micros() as u64 * 5 / 4).max(lead - (lead - floor) / 16).max(floor))
        });
    }

    /// What a stream does in this step, with the command that starts it. A stream that cannot
    /// start, as one whose voice was removed, fails alone and with nothing of it begun.
    fn plan(&self, sessions: &mut HashMap<u64, Session>, input: &StepInput, now: Instant, commands: &mut Vec<Command>) -> Result<Next> {
        let session = sessions.get_mut(&input.stream).ok_or_else(|| Error::Inference(format!("codeclm stream {} is not open", input.stream)))?;
        session.flow.receive(&input.units, input.end_of_input);
        if session.flow.draft.is_none() {
            session.flow.draft = self.draft(&session.flow)?;
        }
        let next = session.flow.next(now, Duration::from_micros(self.lead.load(Ordering::Relaxed)));
        if let Next::Start(until) | Next::Extend(until) = next {
            let draft = session.flow.draft.as_ref().expect("the loop is handed a draft");
            let request = Box::new(self.request(input.stream, draft, &session.params, session.adapter.as_deref(), session.alignment, session.seed, until)?);
            if matches!(next, Next::Extend(_)) {
                session.flow.resumed_at = Some(now);
            }
            session.flow.begin(until);
            self.running.fetch_add(usize::from(matches!(next, Next::Start(_))), Ordering::Relaxed); // Beside `begin`, which `close` reads: a step that fails later leaves the two in step.
            commands.push(if matches!(next, Next::Start(_)) { Command::Start(request) } else { Command::Extend(request) });
        }
        Ok(next)
    }

    fn sessions(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Session>> {
        self.sessions.lock().unwrap_or_else(std::sync::PoisonError::into_inner) // Closing the streams of a step that panicked still needs the lock.
    }
}

impl Model for CodecLm {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> Vec<String> {
        self.voices.names()
    }

    fn health(&self) -> Result<()> {
        self.shared.health()
    }

    fn add_voice(&self, name: &str, recording: &Recording) -> Result<()> {
        self.put_voice(name, recording)
    }

    fn remove_voice(&self, name: &str) -> Result<()> {
        self.drop_voice(name)
    }

    fn rescan(&self) -> Result<Rescan> {
        self.rescan_folder()
    }

    fn variants(&self) -> Vec<String> {
        self.adapters.all()
    }

    fn add_variant(&self, name: &str, weights: &[u8]) -> Result<()> {
        self.put_adapter(name, weights)
    }

    fn remove_variant(&self, name: &str) -> Result<()> {
        self.drop_adapter(name)
    }

    fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }

    fn text_input(&self) -> TextInput {
        TextInput::Incremental
    }

    fn fixed_settings(&self) -> &'static [&'static str] {
        &["cache_gb", "cached_voices", "adapter_rank", "adapter_gb"]
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let params = parse_settings(spec.settings)?;
        let seed = params.seed.unwrap_or_else(|| RandomState::new().hash_one(stream));
        self.sessions().insert(stream, Session { params, adapter: spec.variant.map(str::to_owned), alignment: spec.alignment, seed, flow: Flow::default() });
        Ok(())
    }

    fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>> {
        inputs.iter().map(|input| self.vocabulary.tokenize(input.text, &input.scope.controls, input.styles, input.cues)).collect()
    }

    fn max_tokens(&self) -> usize {
        MAX_UNIT_TOKENS
    }

    fn capacity(&self) -> usize {
        self.max_batch.saturating_sub(self.running.load(Ordering::Relaxed))
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<Result<StepOutput>>> {
        let now = Instant::now();
        let mut sessions = self.sessions();
        let mut commands = Vec::new();
        let nexts = batch.iter().map(|input| self.plan(&mut sessions, input, now, &mut commands)).collect::<Vec<_>>();
        drop(sessions);
        self.shared.send(commands);
        let listens = |next: &Result<Next>| matches!(next, Ok(Next::Start(_) | Next::Extend(_) | Next::Collect));
        let listening = batch.iter().zip(&nexts).filter(|(_, next)| listens(next)).map(|(input, _)| input.stream).collect::<Vec<_>>();
        // A unit to report finished is reported at once: its stream starts nothing before.
        let patience = if nexts.iter().any(|next| matches!(next, Ok(Next::Finish(_)))) { Duration::ZERO } else { PATIENCE };
        let mut chunks = self.shared.collect(&listening, patience)?.into_iter();
        let mut sessions = self.sessions();
        let outputs = batch.iter().zip(nexts).map(|(input, next)| {
            let next = next?;
            let flow = &mut sessions.get_mut(&input.stream).expect("presence was checked above").flow;
            let silent = |unit: u64, progress: Progress| StepOutput { audio: Vec::new(), alignment: None, unit, progress };
            Ok(match next {
                Next::Finish(unit) => {
                    flow.finish();
                    silent(unit, Progress::Finished)
                }
                Next::Wait => silent(flow.unit(), Progress::NeedsInput),
                Next::Idle => silent(flow.unit(), Progress::Rendering),
                Next::Start(_) | Next::Extend(_) | Next::Collect => {
                    let Some(chunk) = chunks.next().expect("a listening stream has an answer") else {
                        return Ok(silent(flow.unit(), Progress::Rendering));
                    };
                    if let Some(resumed_at) = flow.resumed_at.take_if(|_| !chunk.audio.is_empty()) {
                        self.took(resumed_at.elapsed());
                    }
                    let progress = flow.collected(chunk.stage, chunk.audio.len(), self.manifest.sample_rate, now)?;
                    if progress == Progress::Finished {
                        self.running.fetch_sub(1, Ordering::Relaxed);
                    }
                    StepOutput { audio: chunk.audio, alignment: chunk.alignment, unit: chunk.unit, progress }
                }
            })
        });
        Ok(outputs.collect())
    }

    fn close(&self, stream: u64) -> Result<()> {
        if let Some(session) = self.sessions().remove(&stream) {
            self.running.fetch_sub(usize::from(session.flow.running()), Ordering::Relaxed);
            self.shared.send(vec![Command::Close(stream)]);
        }
        Ok(())
    }
}
