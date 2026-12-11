use std::collections::VecDeque;

use crate::models::base::{Progress, StepOutput, Unit};
use crate::{Alignment, AlignmentItem, AlignmentType};

use super::postprocessing::alignment;
use super::preprocessing::StyleTts2Params;
use super::text::PreparedText;
use super::utterance::{Carry, Utterance};

const FRAME_MS: u64 = 25;

pub(super) struct Session {
    pub params: StyleTts2Params,
    pub alignment: AlignmentType,
    /// Voice and style of the previously started unit; interpolated into the next one for
    /// prosodic continuity.
    pub previous_style: Option<(String, Vec<f32>)>,
    pub pending: VecDeque<Unit>,
    pub active: Option<Active>,
    /// Where the stream's last finished unit left off; none before its first.
    pub carry: Option<Carry>,
}

/// A unit whose durations are predicted and whose audio is rendered window by window.
pub(super) struct Active {
    pub unit: Unit,
    pub text: PreparedText,
    pub durations: Vec<i32>,
    pub utterance: Utterance,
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
        let active = session.active.take().expect("checked above");
        session.carry = Some(active.utterance.finish());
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
    Alignment { items, kind: alignment.kind, whole: alignment.whole }
}
