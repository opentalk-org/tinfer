use std::ops::Range;
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

use crate::markup::Feature;

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum Error {
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    Catalog(String),
    #[error("request cancelled")]
    Cancelled,
    #[error("{0}")]
    Inference(String),
    /// An input uses a feature or value the stream's model cannot render; `input` is its
    /// index in the batch that was pushed.
    #[error("{message}")]
    Unsupported { input: usize, message: String },
    /// The model serves as many streams as it is configured for; retry later.
    #[error("{0}")]
    Busy(String),
    #[error("engine stopped")]
    Shutdown,
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum AlignmentType {
    #[default]
    Word,
    Char,
    Phoneme,
    None,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AlignmentItem {
    pub item: String,
    /// UTF-8 byte range: within the unit text when a model returns it, within the original
    /// input once the engine delivers it.
    pub span: Range<usize>,
    pub start_ms: u64,
    pub end_ms: u64,
    /// It was still being said when its chunk left: `end_ms` is how far it had come, not its end.
    pub open: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Alignment {
    pub items: Vec<AlignmentItem>,
    pub kind: AlignmentType,
    /// Every item is in one chunk only; otherwise a chunk's last item may go on in the next.
    pub whole: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioChunk {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub chunk_index: u64,
    /// UTF-8 byte range of the original input this audio renders; empty for inserted silence.
    pub source: Range<usize>,
    /// Position of the first sample on the utterance clock, which counts model samples
    /// including inserted silence.
    pub start_us: u64,
    /// Alignment times are relative to the start of this chunk.
    pub alignment: Option<Alignment>,
}

impl AudioChunk {
    pub fn merge(chunks: Vec<Self>) -> Result<Self> {
        let sample_rate = chunks.first().map_or(0, |chunk| chunk.sample_rate);
        if chunks.iter().any(|chunk| chunk.sample_rate != sample_rate) {
            return Err(Error::Inference("inconsistent sample rates".into()));
        }
        let end = chunks.iter().map(|chunk| chunk.source.end).max().unwrap_or(0);
        Ok(Self { audio: chunks.into_iter().flat_map(|chunk| chunk.audio).collect(), sample_rate, source: 0..end, ..Self::default() })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelInfo {
    pub model_id: String,
    pub supported_languages: Vec<String>,
    pub default_language: String,
    pub sample_rate: u32,
    /// Features the model renders itself; see `markup::Resolution`.
    pub features: Vec<Feature>,
    /// The style names it renders, when it renders styles: a `style` names one of them.
    pub styles: Vec<String>,
    /// The vocalization kinds it renders, when it renders actions: a `do` names one.
    pub actions: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct StreamParams {
    pub timeout: Duration,
    /// The trace the stream's log lines join.
    pub trace: crate::Trace,
    pub alignment_type: AlignmentType,
    /// Requested language; the model's default language when absent.
    pub language: Option<String>,
    /// Overrides merged over the model's configured settings.
    pub model: serde_json::Value,
}
