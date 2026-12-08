//! A text-to-speech language model over delayed codec codes. A request continues a voice's
//! prefix, a reference recording's transcript and codes, with its text and then generates rows
//! of codes, 40 ms of audio a row, which the codec decodes as they come.
//!
//! Text may carry control tags, `<|category:tag|>`. With `tag_guidance` other than 1 a tagged
//! unit runs twice, with and without its tags, and samples from how the two differ.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::base::{Model, Progress, SessionSpec, StepInput, StepOutput, TextInput, Token, TokenizeInput, Unit};
use crate::gpu::{Context, Gpu};
use crate::{Alignment, AlignmentType, Device, Error, ModelConfig, ModelInfo, Result};

mod align;
mod manifest;
mod native;
mod runner;
mod sampling;
mod settings;
mod take;
mod tokens;
mod voice;
mod windows;

use align::{Head, Pointer};
use manifest::Manifest;
use native::{CODEBOOKS, Network, Pool, RowInput, forward};
use runner::{FILL_ROWS, Runner, Start, VOICE_TABLES};
use sampling::{Delay, Random};
use settings::{Params, parse_settings};
use take::{Take, row_limit};
use tokens::Vocabulary;
use windows::{CODEC_FRAMES, CODEC_WINDOWS};

/// Text tokens one unit holds, beside the two that frame it.
const MAX_UNIT_TOKENS: usize = 598;
/// Passes one step runs at most before it returns what audio there is.
const PASSES: usize = 4;

struct Session {
    params: Params,
    alignment: AlignmentType,
    seed: u64,
    pending: VecDeque<Unit>,
    take: Option<Take>,
}

/// What a step hands out for one take.
struct Chunk {
    audio: Vec<f32>,
    alignment: Option<Alignment>,
    /// Frames of the take handed out with it.
    emitted: usize,
    last: bool,
}

struct CodecLm {
    info: ModelInfo,
    voices: Vec<String>,
    manifest: Manifest,
    vocabulary: Vocabulary,
    /// Word timings, when the export has the head for them.
    head: Option<Head>,
    sessions: Mutex<HashMap<u64, Session>>,
    /// Takes of closed streams, for the next step to take their pages and tables back.
    abandoned: Mutex<Vec<Take>>,
    /// Units delivered and not finished.
    running: AtomicUsize,
    max_batch: usize,
    // Dropped before the network whose weights its passes read.
    runner: Mutex<Runner>,
    network: Network,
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
    // A unit holds two tables when its tags are guided.
    let stream_tables = 2 * config.max_batch;
    let pool = Pool::new(context, Pool::pages_in((f64::from(params.cache_gb) * 1e9) as usize), stream_tables + VOICE_TABLES + 1)?;
    let mut gpu = Gpu::new(context)?;
    let trash = pool.trash() as i32;
    let filler = RowInput { token: 0, codes: [0; CODEBOOKS], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0 };
    gpu.reserve_for(|gpu| {
        forward(gpu, &network, &pool, &vec![filler; stream_tables + FILL_ROWS], 0, true)?;
        network.codec.decode(gpu, &vec![0; CODEC_WINDOWS * CODEC_FRAMES * CODEBOOKS], CODEC_WINDOWS, CODEC_FRAMES).map(drop)
    })?;
    pool.clear(&mut gpu)?;
    let voices = manifest.voices.keys().cloned().collect();
    Ok(Arc::new(CodecLm {
        info: ModelInfo {
            model_id: config.id.clone(),
            supported_languages: manifest.supported_languages.clone(),
            default_language: manifest.default_language.clone(),
            sample_rate: manifest.sample_rate,
            features: Vec::new(),
        },
        voices,
        manifest,
        vocabulary,
        head: Head::load(&config.path.join("native/alignment.safetensors"))?,
        sessions: Mutex::new(HashMap::new()),
        abandoned: Mutex::new(Vec::new()),
        running: AtomicUsize::new(0),
        max_batch: config.max_batch,
        runner: Mutex::new(Runner::new(gpu, pool, stream_tables)),
        network,
    }))
}

impl Model for CodecLm {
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
        let params = parse_settings(spec.settings)?;
        let seed = params.seed.unwrap_or_else(|| RandomState::new().hash_one(stream));
        let session = Session { params, alignment: spec.alignment, seed, pending: VecDeque::new(), take: None };
        self.sessions.lock().expect("codeclm session lock poisoned").insert(stream, session);
        Ok(())
    }

    fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>> {
        inputs.iter().map(|input| self.vocabulary.tokenize(input.text)).collect()
    }

    fn max_tokens(&self) -> usize {
        MAX_UNIT_TOKENS
    }

    fn capacity(&self) -> usize {
        self.max_batch.saturating_sub(self.running.load(Ordering::Relaxed))
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>> {
        let mut sessions = self.take(batch)?;
        let result = self.render(&mut sessions);
        let mut shared = self.sessions.lock().expect("codeclm session lock poisoned");
        shared.extend(batch.iter().map(|input| input.stream).zip(sessions));
        result
    }

    fn close(&self, stream: u64) -> Result<()> {
        let session = self.sessions.lock().expect("codeclm session lock poisoned").remove(&stream);
        if let Some(session) = session {
            self.running.fetch_sub(session.pending.len() + usize::from(session.take.is_some()), Ordering::Relaxed);
            self.abandoned.lock().expect("codeclm abandoned lock poisoned").extend(session.take);
        }
        Ok(())
    }
}

impl CodecLm {
    /// Moves the batch's sessions out of the shared map so the device runs without its lock.
    fn take(&self, batch: &[StepInput]) -> Result<Vec<Session>> {
        let mut shared = self.sessions.lock().expect("codeclm session lock poisoned");
        if let Some(input) = batch.iter().find(|input| !shared.contains_key(&input.stream)) {
            return Err(Error::Inference(format!("codeclm stream {} is not open", input.stream)));
        }
        self.running.fetch_add(batch.iter().map(|input| input.units.len()).sum(), Ordering::Relaxed);
        Ok(batch
            .iter()
            .map(|input| {
                let mut session = shared.remove(&input.stream).expect("presence was checked above");
                session.pending.extend(input.units.iter().cloned());
                session
            })
            .collect())
    }

    /// Starts the session's next unit when the pool has room for it; it waits otherwise.
    fn start(&self, runner: &mut Runner, session: &mut Session) -> Result<()> {
        let unit = session.pending.front().ok_or_else(|| Error::Inference("codeclm step has no unit".into()))?;
        let ids = || unit.tokens.iter().map(|token| token.id);
        let guided = session.params.tag_guidance != 1.0 && ids().any(|id| self.vocabulary.is_tag(id));
        let tagged = self.vocabulary.request(ids());
        let rows = row_limit(tagged.len());
        let start = Start {
            voice: &unit.scope.voice,
            path: &self.manifest.voices[&unit.scope.voice],
            tagged,
            plain: guided.then(|| self.vocabulary.request(ids().filter(|id| !self.vocabulary.is_tag(*id)))),
        };
        let Some(granted) = runner.start(&self.network, start, rows)? else { return Ok(()) };
        let timed = self.head.is_some() && matches!(session.alignment, AlignmentType::Word | AlignmentType::Char);
        let words = timed.then(|| self.vocabulary.words(&unit.text, &ids().collect::<Vec<_>>())).flatten();
        session.take = Some(Take {
            unit: unit.id,
            text: unit.text.clone(),
            alignment: session.alignment,
            pointer: words.map(Pointer::new),
            voice: granted.voice,
            prefix_length: granted.prefix_length,
            tagged: granted.tagged,
            plain: granted.plain,
            guidance: session.params.tag_guidance,
            temperature: session.params.temperature,
            top_k: session.params.top_k,
            // Each unit of a stream draws its own numbers, repeatably for a given seed.
            random: Random::new(session.seed.wrapping_add(unit.id.wrapping_mul(0x9E37_79B9_7F4A_7C15))),
            delay: Delay::default(),
            rows: Vec::new(),
            next: None,
            live: true,
            emitted: 0,
        });
        session.pending.pop_front();
        Ok(())
    }

    fn render(&self, sessions: &mut [Session]) -> Result<Vec<StepOutput>> {
        let mut runner = self.runner.lock().expect("codeclm runner lock poisoned");
        for take in self.abandoned.lock().expect("codeclm abandoned lock poisoned").drain(..) {
            runner.release(take);
        }
        for session in sessions.iter_mut().filter(|session| session.take.is_none()) {
            self.start(&mut runner, session)?;
        }
        for _ in 0..PASSES {
            let mut takes = sessions.iter_mut().filter_map(|session| session.take.as_mut()).collect::<Vec<_>>();
            if !runner.pass(&self.network, self.head.as_ref(), &mut takes)? || takes.iter().any(|take| take.window().is_some()) {
                break;
            }
        }
        let due = sessions
            .iter()
            .enumerate()
            .filter_map(|(index, session)| session.take.as_ref().and_then(|take| take.window().map(|window| (index, take, window))))
            .collect::<Vec<_>>();
        let audible =
            due.iter().filter(|(_, _, window)| !window.sent.is_empty()).map(|(_, take, window)| (*take, window)).collect::<Vec<_>>();
        let mut audio = runner.decode(&self.network, &audible)?.into_iter();
        let mut chunks = due
            .iter()
            .map(|(index, take, window)| {
                let audio = if window.sent.is_empty() { Vec::new() } else { audio.next().expect("a chunk per audible window") };
                (*index, Chunk { audio, alignment: take.timings(window), emitted: window.sent.end, last: window.last })
            })
            .collect::<HashMap<_, _>>();
        Ok(sessions
            .iter_mut()
            .enumerate()
            .map(|(index, session)| {
                let Some(take) = &mut session.take else {
                    // The unit waits for room in the pool.
                    let unit = session.pending.front().expect("a session without a take has a unit, checked at its start");
                    return StepOutput { audio: Vec::new(), alignment: None, unit: unit.id, progress: Progress::Rendering };
                };
                let unit = take.unit;
                let Some(chunk) = chunks.remove(&index) else {
                    return StepOutput { audio: Vec::new(), alignment: None, unit, progress: Progress::Rendering };
                };
                take.emitted = chunk.emitted;
                if chunk.last {
                    runner.release(session.take.take().expect("checked above"));
                    self.running.fetch_sub(1, Ordering::Relaxed);
                }
                let progress = if chunk.last { Progress::Finished } else { Progress::Rendering };
                StepOutput { audio: chunk.audio, alignment: chunk.alignment, unit, progress }
            })
            .collect())
    }
}
