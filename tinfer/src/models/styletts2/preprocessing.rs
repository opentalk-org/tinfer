use std::collections::HashMap;
use std::sync::Mutex;

use serde::Deserialize;

use super::manifest::Manifest;
use super::native::{EncoderInput, StyleControls};
use super::text::PreparedText;
use super::tokens::{Vocabulary, to_prepared};
use super::voice::Voice;
use crate::models::{Controls, Token};
use crate::{Error, Result};

const MAX_DIFFUSION_STEPS: usize = 5;
/// The most tokens the encoder takes, its position limit: a leading pad token, then the unit's.
pub(super) const MAX_TOKENS: usize = 512;
/// The most tokens of a unit.
pub(super) const MAX_UNIT_TOKENS: usize = MAX_TOKENS - 1;
/// The voice's style: acoustic half, then prosodic half.
pub(super) const STYLE: usize = 256;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StyleTts2Params {
    pub use_diffusion: bool,
    pub phonemized: bool,
    pub embedding_scale: f32,
    pub diffusion_steps: usize,
    pub style_interpolation_factor: f32,
    pub alpha: f32,
    pub beta: f32,
    pub speed: f32,
    pub seed: Option<u64>,
    pub apply_text_normalization: String,
}

/// One unit to start, borrowing its stream's session.
pub(super) struct StartItem<'a> {
    pub tokens: &'a [Token],
    /// The unit's text, which token sources point into and the voice picks its reference by.
    pub text: &'a str,
    pub voice: &'a str,
    pub controls: &'a Controls,
    pub params: &'a StyleTts2Params,
    pub previous_style: Option<&'a [f32]>,
}

/// One start call's encoder inputs, owned, with what the windows after it need per item.
pub(super) struct PreparedBatch {
    pub encoder: EncoderBatch,
    pub texts: Vec<PreparedText>,
    /// Frames per predicted frame: the requested speed, slowed down for longer texts.
    pub speeds: Vec<f32>,
    pub seeds: Vec<u64>,
}

/// Owned `EncoderInput` data; see there for layouts.
pub(super) struct EncoderBatch {
    batch: usize,
    tokens: Vec<i32>,
    pub lengths: Vec<i32>,
    reference: Vec<f32>,
    noise: Vec<f32>,
    step_noise: Vec<f32>,
    sigmas: Vec<f32>,
    scale: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    use_diffusion: Vec<i32>,
    has_previous: Vec<i32>,
    previous: Vec<f32>,
    interpolation: Vec<f32>,
}

impl EncoderBatch {
    /// The largest batch the encoder takes, for sizing its arena: values do not matter.
    pub fn largest(batch: usize) -> Self {
        let sigmas = diffusion_schedule(MAX_DIFFUSION_STEPS);
        Self {
            batch,
            tokens: vec![0; batch * MAX_TOKENS],
            lengths: vec![MAX_TOKENS as i32; batch],
            reference: vec![0.0; batch * STYLE],
            noise: vec![0.0; batch * STYLE],
            step_noise: vec![0.0; batch * (sigmas.len() - 1) * STYLE],
            sigmas,
            scale: vec![1.0; batch],
            alpha: vec![0.0; batch],
            beta: vec![0.0; batch],
            use_diffusion: vec![1; batch],
            has_previous: vec![1; batch],
            previous: vec![0.0; batch * STYLE],
            interpolation: vec![0.0; batch],
        }
    }

    /// The encoder's input, writing each item's token features from its row of `targets` on.
    pub fn input<'a>(&'a self, targets: &'a [i32]) -> EncoderInput<'a> {
        EncoderInput {
            batch: self.batch,
            tokens: &self.tokens,
            lengths: &self.lengths,
            targets,
            reference: &self.reference,
            noise: &self.noise,
            step_noise: &self.step_noise,
            sigmas: &self.sigmas,
            controls: StyleControls {
                scale: &self.scale,
                alpha: &self.alpha,
                beta: &self.beta,
                use_diffusion: &self.use_diffusion,
                has_previous: &self.has_previous,
                previous: &self.previous,
                interpolation: &self.interpolation,
            },
        }
    }
}

pub(super) fn validate_settings(value: &serde_json::Value) -> Result<()> {
    if !value.as_object().is_some_and(|settings| settings.contains_key("seed")) {
        return Err(Error::Validation("StyleTTS2 setting seed is required; use null for no fixed seed".into()));
    }
    serde_json::from_value::<StyleTts2Params>(value.clone())
        .map(|_| ())
        .map_err(|error| Error::Validation(format!("invalid StyleTTS2 settings: {error}")))
}

/// Parses and range-checks the merged settings of one stream.
pub(super) fn parse_settings(settings: &serde_json::Map<String, serde_json::Value>) -> Result<StyleTts2Params> {
    let params: StyleTts2Params = serde_json::from_value(serde_json::Value::Object(settings.clone()))
        .map_err(|error| Error::Validation(format!("invalid StyleTTS2 parameters: {error}")))?;
    if params.diffusion_steps < 2
        || params.diffusion_steps > MAX_DIFFUSION_STEPS
        || !params.speed.is_finite()
        || params.speed <= 0.0
        || !params.alpha.is_finite()
        || !params.beta.is_finite()
        || !params.embedding_scale.is_finite()
        || !matches!(params.apply_text_normalization.as_str(), "auto" | "on" | "off")
    {
        return Err(Error::Validation("invalid StyleTTS2 generation parameters".into()));
    }
    Ok(params)
}

/// Builds the encoder inputs of units that share one diffusion schedule.
pub(super) fn prepare(
    items: &[StartItem],
    manifest: &Manifest,
    vocabulary: &Vocabulary,
    voices: &Mutex<HashMap<String, Voice>>,
) -> Result<PreparedBatch> {
    let params = items.iter().map(|item| item.params).collect::<Vec<_>>();
    assert!(items.iter().all(|item| (1..=MAX_UNIT_TOKENS).contains(&item.tokens.len())), "the engine delivers units within the token limit");
    let texts = items.iter().map(|item| to_prepared(item.text.len(), item.tokens, vocabulary)).collect::<Vec<_>>();
    let all_tokens = items
        .iter()
        .map(|item| std::iter::once(0).chain(item.tokens.iter().map(|token| i64::from(token.id))).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut reference = Vec::with_capacity(items.len() * STYLE);
    for item in items {
        let mut cache = voices.lock().expect("StyleTTS2 voice cache lock poisoned");
        if !cache.contains_key(item.voice) {
            let path = manifest.voices.get(item.voice).ok_or_else(|| Error::Catalog(format!("voice not found: {}", item.voice)))?;
            cache.insert(item.voice.to_owned(), Voice::read(path)?);
        }
        reference.extend_from_slice(cache[item.voice].style_for(item.text));
    }
    let batch = items.len();
    let width = all_tokens.iter().map(Vec::len).max().expect("model batch is non-empty");
    let mut tokens = vec![0; batch * width];
    for (item, values) in all_tokens.iter().enumerate() {
        for (slot, token) in tokens[item * width..].iter_mut().zip(values) {
            *slot = i32::try_from(*token).expect("token ids index the symbol table");
        }
    }
    let sigmas = diffusion_schedule(params[0].diffusion_steps);
    let steps = sigmas.len() - 1;
    let seeds = params.iter().enumerate().map(|(index, value)| value.seed.unwrap_or(index as u64)).collect::<Vec<_>>();
    let mut previous = Vec::with_capacity(batch * STYLE);
    for item in items {
        match item.previous_style {
            Some(style) => previous.extend_from_slice(style),
            None => previous.extend(std::iter::repeat_n(0.0, STYLE)),
        }
    }
    let encoder = EncoderBatch {
        batch,
        tokens,
        lengths: all_tokens.iter().map(|tokens| tokens.len() as i32).collect(),
        reference,
        noise: seeds.iter().flat_map(|seed| gaussian(*seed, STYLE)).collect(),
        step_noise: seeds.iter().flat_map(|seed| gaussian(seed.wrapping_add(1), steps * STYLE)).collect(),
        sigmas,
        scale: params.iter().map(|value| value.embedding_scale).collect(),
        alpha: params.iter().map(|value| value.alpha).collect(),
        beta: params.iter().map(|value| value.beta).collect(),
        use_diffusion: params.iter().map(|value| i32::from(value.use_diffusion)).collect(),
        has_previous: items.iter().map(|item| i32::from(item.previous_style.is_some())).collect(),
        previous,
        interpolation: items
            .iter()
            .map(|item| item.controls.stability.map_or(item.params.style_interpolation_factor, |stability| stability as f32))
            .collect(),
    };
    let speeds = params.iter().map(|value| value.speed).collect();
    Ok(PreparedBatch { encoder, texts, speeds, seeds })
}

/// Standard normal noise from xorshift64. The seed is scrambled with splitmix64 first: xorshift
/// never leaves state zero, so seed 0 would give one constant value, whose norm overflows the
/// diffusion network.
pub(super) fn gaussian(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D049BB133111EB);
    state ^= state >> 31;
    let mut output = Vec::with_capacity(count);
    while output.len() < count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let first = ((state >> 11) as f64 + 1.0) / ((1_u64 << 53) as f64 + 1.0);
        state = state.wrapping_mul(0x9E3779B97F4A7C15);
        let second = ((state >> 11) as f64 + 1.0) / ((1_u64 << 53) as f64 + 1.0);
        output.push((-2.0 * first.ln()).sqrt().mul_add((std::f64::consts::TAU * second).cos(), 0.0) as f32);
    }
    output
}

pub(super) fn diffusion_schedule(steps: usize) -> Vec<f32> {
    assert!((2..=MAX_DIFFUSION_STEPS).contains(&steps), "diffusion step invariant violated");
    let start = 3.0_f32.powf(1.0 / 9.0);
    let end = 0.0001_f32.powf(1.0 / 9.0);
    let mut schedule = (0..steps).map(|index| (start + (end - start) * index as f32 / (steps - 1) as f32).powi(9)).collect::<Vec<_>>();
    *schedule.last_mut().expect("validated diffusion schedule is non-empty") = 0.0001;
    schedule
}
