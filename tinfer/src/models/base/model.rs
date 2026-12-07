use crate::{Alignment, AlignmentType, ModelInfo, Result};

/// How the engine hands committed text to a model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextInput {
    /// Sentence-aligned units, one at a time: the next unit arrives only after the previous
    /// one is finished. Suits models that need a whole utterance to plan durations.
    Sentences,
    /// Committed text arrives as soon as it is committed, while earlier units still render.
    /// Suits autoregressive models that consume text incrementally.
    Incremental,
}

/// Everything a model needs to open one stream; settings are parsed once, here.
pub struct SessionSpec<'a> {
    pub alignment: AlignmentType,
    pub settings: &'a serde_json::Map<String, serde_json::Value>,
}

/// Resolved delivery for a unit. The engine validates voice and language before delivery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Scope {
    pub voice: String,
    pub language: String,
}

/// Committed text for one stream. Ids increase per stream; alignment byte spans are relative to `text`.
#[derive(Clone, Debug)]
pub struct Unit {
    pub id: u64,
    pub text: String,
    pub scope: Scope,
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

/// A loaded model. The engine guarantees per stream: `open` precedes every `step`, a stream
/// is in at most one `step` at a time, and `close` is called exactly once, never during a step.
pub trait Model: Send + Sync {
    fn info(&self) -> &ModelInfo;
    fn voices(&self) -> &[String];
    fn sample_rate(&self) -> u32;
    fn text_input(&self) -> TextInput;
    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()>;
    /// Renders the next part of each stream. Every stream in `batch` has a unit that is
    /// unfinished, either received earlier or in this input. With `end_of_input` set, a
    /// model must not answer `NeedsInput`.
    fn step(&self, batch: &[StepInput]) -> Result<Vec<StepOutput>>;
    fn close(&self, stream: u64) -> Result<()>;
}
