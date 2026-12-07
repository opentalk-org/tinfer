use std::collections::VecDeque;

use crate::models::base::native::ffi;
use crate::models::base::{Progress, StepOutput, Unit};
use crate::{Alignment, AlignmentItem, AlignmentType, Result};

use super::postprocessing::{alignment, f32_values, find, i32_values};
use super::preprocessing::StyleTts2Params;
use super::text::PreparedText;

const STYLE_WIDTH: usize = 256;
const FRAME_MS: u64 = 25;

pub(super) struct Session {
    pub params: StyleTts2Params,
    pub alignment: AlignmentType,
    /// Voice and style of the previously started unit; interpolated into the next one for
    /// prosodic continuity.
    pub previous_style: Option<(String, Vec<f32>)>,
    pub pending: VecDeque<Unit>,
    pub active: Option<Active>,
}

/// A unit whose durations are predicted and whose audio is rendered window by window.
pub(super) struct Active {
    pub unit: Unit,
    pub text: PreparedText,
    pub durations: Vec<i32>,
}

pub(super) struct Started {
    pub durations: Vec<i32>,
    pub style: Vec<f32>,
}

pub(super) struct Window {
    pub audio: Vec<f32>,
    pub start_frame: u64,
    pub frame_count: u64,
    pub complete: bool,
}

/// Continuity only holds within one voice: another voice's style would bleed into the new one.
pub(super) fn continuing_style<'a>(previous: &'a Option<(String, Vec<f32>)>, voice: &str) -> Option<&'a [f32]> {
    previous.as_ref().filter(|(previous, _)| previous == voice).map(|(_, style)| style.as_slice())
}

/// Splits the native start output into per-item durations and styles.
pub(super) fn started(batch: usize, tensors: &[ffi::Tensor]) -> Result<Vec<Started>> {
    let duration_tensor = find(tensors, "durations", ffi::DType::I32)?;
    let style_tensor = find(tensors, "style", ffi::DType::F32)?;
    let durations = i32_values(duration_tensor)?;
    let styles = f32_values(style_tensor)?;
    if duration_tensor.shape.len() != 2
        || duration_tensor.shape[0] != batch as i64
        || durations.len() % batch != 0
        || style_tensor.shape.as_slice() != [batch as i64, STYLE_WIDTH as i64]
        || styles.len() != batch * STYLE_WIDTH
    {
        return Err(crate::Error::Inference("native StyleTTS2 start output differs from batch".into()));
    }
    let stride = durations.len() / batch;
    Ok((0..batch)
        .map(|index| Started {
            durations: durations[index * stride..(index + 1) * stride].to_vec(),
            style: styles[index * STYLE_WIDTH..(index + 1) * STYLE_WIDTH].to_vec(),
        })
        .collect())
}

/// Splits the native continuation output into per-item audio windows.
pub(super) fn continued(batch: usize, tensors: &[ffi::Tensor]) -> Result<Vec<Window>> {
    let audio = f32_values(find(tensors, "audio", ffi::DType::F32)?)?;
    let offsets = i32_values(find(tensors, "audio_offsets", ffi::DType::I32)?)?;
    let starts = i32_values(find(tensors, "frame_starts", ffi::DType::I32)?)?;
    let counts = i32_values(find(tensors, "frame_counts", ffi::DType::I32)?)?;
    let complete = i32_values(find(tensors, "complete", ffi::DType::I32)?)?;
    if offsets.len() != batch + 1
        || starts.len() != batch
        || counts.len() != batch
        || complete.len() != batch
        || offsets.first() != Some(&0)
        || offsets.last().copied() != Some(audio.len() as i32)
        || offsets.windows(2).any(|pair| pair[0] < 0 || pair[0] > pair[1])
        || starts.iter().chain(&counts).any(|value| *value < 0)
    {
        return Err(crate::Error::Inference("native StyleTTS2 continuation output differs from batch".into()));
    }
    Ok((0..batch)
        .map(|index| Window {
            audio: audio[offsets[index] as usize..offsets[index + 1] as usize].to_vec(),
            start_frame: starts[index] as u64,
            frame_count: counts[index] as u64,
            complete: complete[index] != 0,
        })
        .collect())
}

/// Builds the step output for one rendered window and retires the unit when it is complete.
pub(super) fn window_output(session: &mut Session, window: Window) -> StepOutput {
    let active = session.active.as_ref().expect("continued sessions have an active unit");
    let start_ms = window.start_frame * FRAME_MS;
    let end_ms = (window.start_frame + window.frame_count) * FRAME_MS;
    let output = StepOutput {
        audio: window.audio,
        alignment: alignment(session.alignment, &active.unit.text, &active.text, &active.durations)
            .map(|value| slice_alignment(value, start_ms, end_ms)),
        unit: active.unit.id,
        progress: if window.complete { Progress::Finished } else { Progress::Rendering },
    };
    if window.complete {
        session.active = None;
    }
    output
}

fn slice_alignment(alignment: Alignment, start_ms: u64, end_ms: u64) -> Alignment {
    let items = alignment
        .items
        .into_iter()
        .filter(|item| item.end_ms > start_ms && item.start_ms < end_ms)
        .map(|item| AlignmentItem {
            start_ms: item.start_ms.saturating_sub(start_ms),
            end_ms: item.end_ms.min(end_ms).saturating_sub(start_ms),
            ..item
        })
        .collect();
    Alignment { items, kind: alignment.kind }
}
