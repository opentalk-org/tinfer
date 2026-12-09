//! A text-to-speech language model over delayed codec codes. A request continues a voice's
//! prefix, a reference recording's transcript and codes, with its text and then generates rows
//! of codes, 40 ms of audio a row, which the codec decodes as they come.
//!
//! Text may carry control tags, `<|category:tag|>`. With `tag_guidance` other than 1 a tagged
//! unit runs twice, with and without its tags, and samples from how the two differ.
//!
//! The model generates on a thread of its own, turn after turn for every stream at once;
//! a step hands it new units and returns the audio that is ready.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::base::{Mark, Model, Progress, Recording, SessionSpec, StepInput, StepOutput, Styling, TextInput, Token, TokenizeInput, VoiceFiles};
use crate::gpu::Context;
use crate::markup::Feature;
use crate::{AlignmentType, Device, Error, ModelConfig, ModelInfo, Result};

mod admit;
mod carry;
mod align;
mod lanes;
mod manifest;
mod native;
mod serve;
mod settings;
mod shared;
mod tags;
mod take;
mod tokens;
mod voice;
mod voices;

use manifest::Manifest;
use native::{Network, PointerHead};
use serve::Serve;
use settings::{Params, parse_settings};
use shared::{Command, Request, Shared};
use tokens::Vocabulary;
use voice::Voice;

/// Text tokens one unit holds, beside the two that frame it.
const MAX_UNIT_TOKENS: usize = 598;
/// How long a step waits for audio before it returns without any, so that new streams and
/// new text reach the loop soon.
const PATIENCE: Duration = Duration::from_millis(2);

struct Session {
    params: Params,
    alignment: AlignmentType,
    seed: u64,
    /// Units handed to the loop and not finished, oldest first.
    units: VecDeque<u64>,
}

struct CodecLm {
    info: ModelInfo,
    voices: VoiceFiles,
    voice_tool: Vec<String>,
    manifest: Manifest,
    vocabulary: Vocabulary,
    /// Whether the export has the head that times words.
    timed: bool,
    sessions: Mutex<HashMap<u64, Session>>,
    /// Units handed to the loop and not finished.
    running: AtomicUsize,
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
    let head = PointerHead::load(context, &config.path.join("native/alignment.safetensors"))?;
    let timed = head.is_some();
    let shared = Arc::new(Shared::default());
    // A unit holds two slots when its tags are guided.
    let serve = Serve::new(context, network, head, vocabulary.frame()?, 2 * config.max_batch, (f64::from(params.cache_gb) * 1e9) as usize, shared.clone())?;
    let serve = std::thread::Builder::new().name("codeclm-serve".into()).spawn(move || serve.run()).map_err(|error| Error::Inference(error.to_string()))?;
    let voices = VoiceFiles::scan(&config.path.join("voices"))?;
    shared.send(voices.all().into_iter().map(|(name, path)| Command::Voice(name, path)).collect());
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
        voice_tool: config.voice_tool.clone(),
        manifest,
        vocabulary,
        timed,
        sessions: Mutex::new(HashMap::new()),
        running: AtomicUsize::new(0),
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
    fn sessions(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Session>> {
        self.sessions.lock().expect("codeclm session lock poisoned")
    }

    /// The batch's new units as requests for the loop.
    fn requests(&self, batch: &[StepInput]) -> Result<Vec<Command>> {
        let mut sessions = self.sessions();
        let mut commands = Vec::new();
        for input in batch {
            let session = sessions.get_mut(&input.stream).ok_or_else(|| Error::Inference(format!("codeclm stream {} is not open", input.stream)))?;
            for unit in &input.units {
                let ids = unit.tokens.iter().map(|token| token.id).collect::<Vec<_>>();
                let ends = unit.cues.iter().rev().find_map(|cue| match &cue.mark {
                    Mark::Styles(styles) => Some(styles),
                    Mark::Action(_) => None,
                });
                let ends = ends.unwrap_or(&unit.styles);
                // A unit continues from the one before only when both are said the same way,
                // which the tags for its rate and pitch are part of.
                let prosody = self.vocabulary.prosody(&unit.scope.controls);
                let delivery = |styles: &[Styling]| prosody.iter().map(|tag| tag.name.to_owned()).chain(styles.iter().map(|style| style.name.clone())).collect::<Vec<_>>();
                // The words tell where the unit is in its text: for timings, and to change
                // the steering where a style opens or closes inside it.
                let timed = matches!(session.alignment, AlignmentType::Word | AlignmentType::Char) || ends != &unit.styles;
                // A unit that does not follow its words still has them, for the unit that
                // continues from it to point into.
                let words = self.timed.then(|| self.vocabulary.words(&unit.text, &unit.tokens)).flatten();
                let timed = timed && words.is_some();
                let steering = self.vocabulary.steering(unit, session.params.tag_guidance, words.as_deref().filter(|_| timed));
                let guided = steering.guided() && ids.iter().any(|id| self.vocabulary.is_tag(*id));
                session.units.push_back(unit.id);
                commands.push(Command::Start(Box::new(Request {
                    stream: input.stream,
                    unit: unit.id,
                    text: unit.text.clone(),
                    voice: unit.scope.voice.clone(),
                    voice_path: self.voices.path(&unit.scope.voice)?,
                    opens: delivery(&unit.styles),
                    closes: delivery(ends),
                    ids: ids.iter().map(|id| *id as i32).collect(),
                    plain: guided.then(|| self.vocabulary.plain(&ids)),
                    words: words.unwrap_or_default(),
                    timed,
                    schedule: steering.later,
                    alignment: session.alignment,
                    params: Params { tag_guidance: steering.start, ..session.params.clone() },
                    // Each unit of a stream draws its own numbers, repeatably for a given seed.
                    seed: (session.seed.wrapping_add(unit.id).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32,
                })));
            }
        }
        Ok(commands)
    }
}

impl Model for CodecLm {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> Vec<String> {
        self.voices.names()
    }

    fn add_voice(&self, name: &str, recording: &Recording) -> Result<()> {
        let path = self.voices.make(name, &self.voice_tool, recording)?;
        if let Err(error) = Voice::read(&path) {
            std::fs::remove_file(&path).map_err(|error| Error::Inference(error.to_string()))?;
            return Err(error);
        }
        self.shared.send(vec![Command::Voice(name.to_owned(), path.clone())]);
        self.voices.list(name, path);
        Ok(())
    }

    fn remove_voice(&self, name: &str) -> Result<()> {
        self.voices.remove(name)?;
        self.shared.send(vec![Command::Forget(name.to_owned())]);
        Ok(())
    }

    fn sample_rate(&self) -> u32 {
        self.manifest.sample_rate
    }

    fn text_input(&self) -> TextInput {
        TextInput::Sentences
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let params = parse_settings(spec.settings)?;
        let seed = params.seed.unwrap_or_else(|| RandomState::new().hash_one(stream));
        self.sessions().insert(stream, Session { params, alignment: spec.alignment, seed, units: VecDeque::new() });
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

    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>> {
        let commands = self.requests(batch)?;
        self.running.fetch_add(commands.len(), Ordering::Relaxed);
        self.shared.send(commands);
        let streams = batch.iter().map(|input| input.stream).collect::<Vec<_>>();
        let chunks = self.shared.collect(&streams, PATIENCE)?;
        let mut sessions = self.sessions();
        Ok(streams
            .iter()
            .zip(chunks)
            .map(|(stream, chunk)| {
                let session = sessions.get_mut(stream).expect("presence was checked with the batch's units");
                let Some(chunk) = chunk else {
                    let unit = *session.units.front().expect("a stream in a step has a unit the loop works on");
                    return StepOutput { audio: Vec::new(), alignment: None, unit, progress: Progress::Rendering };
                };
                if chunk.last {
                    assert_eq!(session.units.pop_front(), Some(chunk.unit), "units finish in the order they were given");
                    self.running.fetch_sub(1, Ordering::Relaxed);
                }
                let progress = if chunk.last { Progress::Finished } else { Progress::Rendering };
                StepOutput { audio: chunk.audio, alignment: chunk.alignment, unit: chunk.unit, progress }
            })
            .collect())
    }

    fn close(&self, stream: u64) -> Result<()> {
        if let Some(session) = self.sessions().remove(&stream) {
            self.running.fetch_sub(session.units.len(), Ordering::Relaxed);
            self.shared.send(vec![Command::Close(stream)]);
        }
        Ok(())
    }
}
