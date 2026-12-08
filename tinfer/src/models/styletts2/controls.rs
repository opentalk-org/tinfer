//! The markup StyleTTS2 renders itself, per unit: rate and duration through the predicted token
//! durations, pitch through the predicted F0, and stability through style interpolation.

use std::time::Duration;

use super::native::SAMPLES_PER_FRAME;
use super::utterance::frames_per_token;
use crate::markup::Feature;
use crate::models::Controls;
use crate::{Error, Result};

/// The markup features StyleTTS2 renders.
pub(super) const DECLARED: [Feature; 4] = [Feature::Rate, Feature::Pitch, Feature::Duration, Feature::Stability];

const FRAME_SECONDS: f64 = SAMPLES_PER_FRAME as f64 / 24_000.0;

/// Frames per token: fitted to the unit's duration when it has one, else the predicted
/// durations at the setting's speed times the markup's rate.
pub(super) fn unit_frames(durations: &[f32], speed: f32, controls: &Controls) -> Vec<i32> {
    match controls.duration {
        Some(target) => fitted_frames(durations, target),
        None => frames_per_token(durations, speed * controls.rate as f32),
    }
}

/// The linear F0 factor of the unit's pitch shift.
pub(super) fn pitch_factor(controls: &Controls) -> f32 {
    2f64.powf(controls.pitch / 12.0) as f32
}

/// Fails a unit whose duration cannot be met within its tolerance: every token, the leading pad
/// included, takes at least one frame, and lengths come in whole frames.
pub(super) fn check_duration(controls: &Controls, tokens: usize) -> Result<()> {
    let (Some(target), Some(tolerance)) = (controls.duration, controls.tolerance) else { return Ok(()) };
    let frames = target_frames(target).max(tokens + 1);
    let achieved = Duration::from_secs_f64(frames as f64 * FRAME_SECONDS);
    let miss = if achieved > target { achieved - target } else { target - achieved };
    match miss <= tolerance {
        true => Ok(()),
        false => Err(Error::Validation(format!(
            "ssml.prosody.duration: {} tokens render in {:.3}s at the closest, outside {:.3}s ± {:.3}s",
            tokens,
            achieved.as_secs_f64(),
            target.as_secs_f64(),
            tolerance.as_secs_f64()
        ))),
    }
}

fn target_frames(target: Duration) -> usize {
    (target.as_secs_f64() / FRAME_SECONDS).round() as usize
}

/// Scales the predicted durations to `target`'s frames: each token keeps one frame, the rest is
/// shared in proportion to the prediction, and rounding goes to the largest remainders.
pub(super) fn fitted_frames(durations: &[f32], target: Duration) -> Vec<i32> {
    let count = durations.len();
    let frames = target_frames(target).max(count);
    let weights = durations.iter().map(|duration| f64::from(duration.max(0.0))).collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    let spare = (frames - count) as f64;
    let shares = weights
        .iter()
        .map(|weight| if total > 0.0 { spare * weight / total } else { spare / count as f64 })
        .collect::<Vec<_>>();
    let mut fitted = shares.iter().map(|share| 1 + share.floor() as i32).collect::<Vec<_>>();
    let left = frames - fitted.iter().map(|frames| *frames as usize).sum::<usize>();
    let mut order = (0..count).collect::<Vec<_>>();
    order.sort_by(|first, second| shares[*second].fract().total_cmp(&shares[*first].fract()));
    for index in order.into_iter().take(left) {
        fitted[index] += 1;
    }
    fitted
}
