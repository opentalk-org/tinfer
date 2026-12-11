use std::ops::Range;
use std::time::Duration;

use super::voices::Recording;
use crate::text::Boundary;
use crate::{Alignment, AlignmentType, Error, ModelInfo, Result};

/// How the engine hands committed text to a model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextInput {
    /// Sentence-aligned units, one at a time: the next unit arrives only after the previous
    /// one is finished. Suits models that need a whole utterance to plan durations.
    Sentences,
    /// Text arrives in whole words as soon as they are there, while earlier units still
    /// render, and a unit tells whether it goes on with the text before it. Suits
    /// autoregressive models that consume text incrementally.
    Incremental,
}

/// Everything a model needs to open one stream; settings are parsed once, here.
pub struct SessionSpec<'a> {
    pub alignment: AlignmentType,
    pub settings: &'a serde_json::Map<String, serde_json::Value>,
}

/// Resolved delivery for a unit. The engine validates voice and language before delivery.
#[derive(Clone, Debug, PartialEq)]
pub struct Scope {
    pub voice: String,
    pub language: String,
    pub controls: Controls,
    /// Linear gain the engine applies to the unit's audio; zero is silent with unchanged timing.
    pub gain: f64,
}

/// A delivery style by its name in the model's list.
#[derive(Clone, Debug, PartialEq)]
pub struct Styling {
    pub name: String,
    /// How strongly it applies, in [0, 1]; absent leaves the model's setting.
    pub strength: Option<f64>,
}

/// Something the markup asks for at a point of a text, without cutting the text there.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    /// Byte offset into the text it belongs to.
    pub at: usize,
    pub mark: Mark,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mark {
    /// A vocalization of a kind in the model's list.
    Action(String),
    /// The styles open from here on, outermost first: a style opened or closed.
    Styles(Vec<Styling>),
}

/// How a unit is said, from the markup enclosing it. A control the model does not declare is
/// rejected before it reaches a unit, so it stays at its neutral value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    /// Speaking rate as a multiple of the model's own.
    pub rate: f64,
    /// Pitch shift in semitones.
    pub pitch: f64,
    /// The length the unit's audio is fitted to, as closely as its tokens allow.
    pub duration: Option<Duration>,
    /// Delivery consistency in [0, 1]; absent leaves the model's setting.
    pub stability: Option<f64>,
}

impl Controls {
    pub const NEUTRAL: Self = Self { rate: 1.0, pitch: 0.0, duration: None, stability: None };
}

/// One of a model's own symbols in a unit, as its `tokenize` produced it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Token {
    /// The model's symbol id.
    pub id: u32,
    /// The byte span of the text this token renders; the tokens of one word share its span.
    pub source: Range<usize>,
    /// The break before this token, where the engine prefers to cut text that does not fit.
    pub boundary: Boundary,
}

/// Committed text of one stream, to convert into the model's tokens.
pub struct TokenizeInput<'a> {
    pub stream: u64,
    pub text: &'a str,
    pub scope: &'a Scope,
    /// The styles open where the text starts, outermost first; each is one the model lists.
    pub styles: &'a [Styling],
    /// What the markup asks for inside the text, in order.
    pub cues: &'a [Cue],
}

/// Committed text for one stream, already in the model's tokens and within `max_tokens`.
/// Ids increase per stream; token sources and alignment byte spans are relative to `text`.
#[derive(Clone, Debug)]
pub struct Unit {
    pub id: u64,
    pub text: String,
    pub scope: Scope,
    /// The unit is more text of the chunk of sentences the unit before it is in. Only an
    /// incremental model gets such units; a unit that does not continue starts a chunk, as
    /// every unit of a sentence model does, and the text before it is complete.
    pub continues: bool,
    /// The styles open where the unit starts, and what the markup asks for inside it, as
    /// its tokens were made with.
    pub styles: Vec<Styling>,
    pub cues: Vec<Cue>,
    /// Never empty: text without tokens renders nothing and never reaches the model.
    pub tokens: Vec<Token>,
}

pub struct StepInput {
    pub stream: u64,
    pub units: Vec<Unit>,
    /// No more text follows the delivered units until the client sends more, so models that
    /// read ahead must render what they have. It holds until a step delivers new units.
    pub end_of_input: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Progress {
    /// More audio for the unit follows on the next step.
    Rendering,
    /// The unit is completely rendered and produces no more audio.
    Finished,
    /// The model cannot continue until it receives more units or `end_of_input`.
    NeedsInput,
}

/// One output per `StepInput`, in the same order.
#[derive(Debug)]
pub struct StepOutput {
    pub audio: Vec<f32>,
    pub alignment: Option<Alignment>,
    /// The unit this output renders; meaningful only when `audio` is nonempty or the unit finished.
    pub unit: u64,
    pub progress: Progress,
}

/// What a look at a model's folder changed: the voices and adapters it took and dropped, and
/// the files it passed over because they are not what their place says.
#[derive(Debug, Default, PartialEq)]
pub struct Rescan {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub refused: Vec<String>,
}

/// A loaded model. The engine guarantees per stream: `open` precedes every `step`, a stream
/// is in at most one `step` at a time, and `close` is called exactly once, never during a step.
pub trait Model: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn voices(&self) -> Vec<String>;
    /// Makes a voice from a recording and serves it from now on.
    fn add_voice(&self, name: &str, recording: &Recording) -> Result<()>;
    /// Stops serving a voice and deletes it; streams that already use it finish with it.
    fn remove_voice(&self, name: &str) -> Result<()>;
    /// The model's adapters, each with its voices. An adapter is weights of the model's own
    /// kind that change how it speaks; a stream gets one by naming one of its voices, which
    /// `voices` lists with the others. Few models take adapters, so one that takes none says
    /// nothing here.
    fn adapters(&self) -> Vec<(String, Vec<String>)> {
        Vec::new()
    }
    /// Takes an adapter from its file as it was uploaded; it has no voices yet.
    /// Brings the model's voices and adapters in line with the files of its folder, so that
    /// one copied there or deleted while the model serves is there, or gone, for the next
    /// stream. A model whose voices are fixed finds nothing changed.
    fn rescan(&self) -> Result<Rescan> {
        Ok(Rescan::default())
    }
    fn add_adapter(&self, _name: &str, _weights: &[u8]) -> Result<()> {
        Err(Error::Validation("the model takes no adapters".into()))
    }
    /// Stops serving an adapter and deletes it with its voices.
    fn remove_adapter(&self, _name: &str) -> Result<()> {
        Err(Error::Validation("the model takes no adapters".into()))
    }
    /// `add_voice` for a voice that speaks with the adapter `adapter`.
    fn add_adapter_voice(&self, _adapter: &str, _name: &str, _recording: &Recording) -> Result<()> {
        Err(Error::Validation("the model takes no adapters".into()))
    }
    fn sample_rate(&self) -> u32;
    fn text_input(&self) -> TextInput;
    /// The settings that hold for the whole model, as the memory it reserves when it loads:
    /// a stream may set every setting but these.
    fn fixed_settings(&self) -> &'static [&'static str];
    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()>;
    /// Converts committed text to the model's tokens, once per text, with the open stream's
    /// settings; one result per input, in order. Called beside `step`, never inside it.
    fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>>;
    /// The most tokens one unit may hold: the engine cuts longer text into several units.
    fn max_tokens(&self) -> usize;
    /// How many more units the model can start now. The engine starts no more per step, so a
    /// step never runs out of model resources.
    fn capacity(&self) -> usize;
    /// Renders the next part of each stream. Every stream in `batch` has a unit that is
    /// unfinished, either received earlier or in this input. With `end_of_input` set, a
    /// model must not answer `NeedsInput`.
    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>>;
    fn close(&self, stream: u64) -> Result<()>;
    /// What keeps the model from rendering, when something does: the server then reports
    /// itself unhealthy, to be taken out of service and restarted. A model that renders
    /// inside `step` has nothing that could stop without a step failing.
    fn health(&self) -> Result<()> {
        Ok(())
    }
}
