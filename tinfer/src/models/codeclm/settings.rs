//! A stream's sampling settings, parsed once when it opens.

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{Error, Result};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Params {
    /// Zero picks the likeliest code every time.
    pub temperature: f32,
    /// Codes of a codebook the sampler chooses among, likeliest first.
    pub top_k: usize,
    /// How strongly control tags steer the speech: 1 as the model renders them, more pushes
    /// further, between 0 and 1 softens. Any value but 1 runs a tagged unit twice, with and
    /// without its tags, so it costs a second row of the batch.
    pub tag_guidance: f32,
    /// Whether a sentence continues from the sentence before it in its stream: that one's
    /// text and audio then come before its own, so the voice goes on as it was instead of
    /// starting again from the reference.
    pub carry: bool,
    /// Repeats a stream's sampling; absent draws a new seed per stream.
    pub seed: Option<u64>,
    /// Device memory for keys and values, shared by every stream and cached voice.
    pub cache_gb: f32,
    /// Voices kept ready at once; one more makes the voice unused longest give way, and that
    /// voice's prefix is run again when it is next asked for.
    pub cached_voices: usize,
    /// The largest rank an adapter may have, a multiple of 16; zero for a model that takes no
    /// adapters. Every
    /// decode step keeps room for it, and a model that takes adapters prepares each step twice.
    pub adapter_rank: usize,
    /// Device memory for the adapters loaded at once.
    pub adapter_gb: f32,
}

pub(super) fn parse_settings(settings: &Map<String, Value>) -> Result<Params> {
    let params: Params = serde_json::from_value(Value::Object(settings.clone()))
        .map_err(|error| Error::Validation(format!("invalid codeclm settings: {error}")))?;
    let valid = params.temperature >= 0.0
        && params.temperature <= 2.0
        && params.top_k >= 1
        && params.tag_guidance.is_finite()
        && params.tag_guidance.abs() <= 10.0
        && params.cache_gb > 0.0
        && (1..=1024).contains(&params.cached_voices)
        && params.adapter_rank <= 1024
        && params.adapter_rank % 16 == 0
        && params.adapter_gb >= 0.0;
    if !valid {
        return Err(Error::Validation("codeclm settings out of range".into()));
    }
    Ok(params)
}
