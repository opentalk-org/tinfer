use super::request::Request;
use super::timeline::Barrier;
use std::time::Duration;

use crate::markup::{Control, Event, Input, Language, Prosody, Setting, Strength, Volume};
use crate::models::{Controls, Cue, Mark, Scope, Styling};
use crate::text::Chunker;
use crate::{Error, Result};

/// An open duration-controlled span: the model fits its whole text to the length, so the text
/// waits until the span closes and renders as one unit.
#[derive(Clone, Copy)]
pub(crate) struct Timed {
    /// `opened` depth of the span's own open input.
    pub depth: usize,
    /// Where the span's text starts.
    pub at: usize,
}

/// What closing an open input undoes.
pub(crate) enum Opened {
    /// The scope that applied before it.
    Scope(Scope),
    /// The styles that were open before it.
    Styles(Vec<Styling>),
    /// A substitution whose enclosed input started at this input offset.
    Substitute { alias: String, input: usize },
}

impl Request {
    /// Applies inputs in order, only if the stream can render all of them.
    pub fn push(&mut self, inputs: Vec<Input>) -> Result<()> {
        self.resolution.check(&inputs)?;
        let mut depth = self.opened.len();
        let mut timed = self.timed.map(|timed| timed.depth);
        for (index, input) in inputs.iter().enumerate() {
            if timed.is_some() && splits(input) {
                return Err(Error::Unsupported {
                    input: index,
                    message: "ssml.prosody.duration: the enclosed input renders as one unit, so it holds only text and substitutions".into(),
                });
            }
            match input {
                Input::Open(control) => {
                    depth += 1;
                    if matches!(control, Control::Prosody(Prosody { duration: Some(_), .. })) {
                        timed = Some(depth);
                    }
                }
                Input::Close => {
                    timed = timed.filter(|opened| *opened != depth);
                    depth = depth.checked_sub(1).ok_or_else(|| Error::Validation("close without an open input".into()))?;
                }
                Input::Text(_) | Input::Event(_) => {}
            }
        }
        for input in inputs {
            self.apply(input)?;
        }
        Ok(())
    }

    /// Engine handling of each feature; see `docs/development/features.md`.
    fn apply(&mut self, input: Input) -> Result<()> {
        match input {
            Input::Text(text) => {
                self.input_length += text.len();
                self.output.heard(text.len());
                if !matches!(self.opened.last(), Some(Opened::Substitute { .. })) {
                    self.append(text);
                }
            }
            Input::Open(Control::Voice(voice)) => self.open_scope(Scope { voice, ..self.input_scope.clone() })?,
            Input::Open(Control::Language(Language::Tag(tag))) => {
                let language = self.resolution.language(&tag).expect("checked languages match a model language");
                self.open_scope(Scope { language, ..self.input_scope.clone() })?;
            }
            Input::Open(Control::Prosody(prosody)) => {
                if prosody.duration.is_some() {
                    self.timed = Some(Timed { depth: self.opened.len() + 1, at: self.text.len() });
                }
                self.open_scope(prosody_scope(&self.input_scope, &prosody))?;
            }
            Input::Open(Control::Stability(stability)) => {
                let controls = Controls { stability: Some(stability), ..self.input_scope.controls };
                self.open_scope(Scope { controls, ..self.input_scope.clone() })?;
            }
            // A style cuts nothing: it is a point in the text, so sentences stay whole.
            Input::Open(Control::Style(style)) => {
                self.opened.push(Opened::Styles(self.marks.input.clone()));
                self.marks.input.push(Styling { name: style.name.expect("checked styles have a name"), strength: style.strength });
                self.marks.pending.push_back(Cue { at: self.text.len(), mark: Mark::Styles(self.marks.input.clone()) });
            }
            Input::Event(Event::Action(action)) => self.marks.pending.push_back(Cue { at: self.text.len(), mark: Mark::Action(action.kind) }),
            Input::Open(Control::Substitute(alias)) => self.opened.push(Opened::Substitute { alias, input: self.input_length }),
            Input::Close => match self.opened.pop().expect("closes are checked against opens") {
                Opened::Scope(scope) => {
                    self.timed = self.timed.filter(|timed| timed.depth != self.opened.len() + 1);
                    self.set_scope(scope)?;
                }
                Opened::Styles(styles) => {
                    self.marks.pending.push_back(Cue { at: self.text.len(), mark: Mark::Styles(styles.clone()) });
                    self.marks.input = styles;
                }
                Opened::Substitute { alias, input } => {
                    let start = self.text.len();
                    self.map.replace(start..start + alias.len(), input..self.input_length);
                    self.append(alias);
                }
            },
            // An explicit time sets the length, whatever the strength.
            Input::Event(Event::Break { time: Some(time), .. }) => self.insert(Barrier::Break(time)),
            // A break with neither time nor strength asks for a strong boundary.
            Input::Event(Event::Break { time: None, strength }) => {
                if let Some(time) = strength_pause(strength.unwrap_or(Strength::Strong)) {
                    self.insert(Barrier::Break(time));
                }
            }
            Input::Event(Event::Pause { min, max }) => self.insert(Barrier::Break(min + (max - min) / 2)),
            Input::Event(Event::Mark(name)) => self.insert(Barrier::Mark(name)),
            input => unreachable!("check rejects {input:?}: neither the engine nor the model renders it"),
        }
        Ok(())
    }

    fn open_scope(&mut self, scope: Scope) -> Result<()> {
        self.opened.push(Opened::Scope(self.input_scope.clone()));
        self.set_scope(scope)
    }

    /// Text after this point renders with `scope`.
    fn set_scope(&mut self, scope: Scope) -> Result<()> {
        let chunker = Chunker::new(&scope.language)?;
        self.input_scope = scope.clone();
        self.insert(Barrier::Scope(scope, chunker));
        Ok(())
    }
}

/// Inputs that would cut a duration-controlled span into several units.
fn splits(input: &Input) -> bool {
    match input {
        Input::Event(event) => !matches!(event, Event::Action(_)),
        Input::Open(control) => !matches!(control, Control::Substitute(_) | Control::Style(_)),
        Input::Text(_) | Input::Close => false,
    }
}

/// The scope inside a prosody element: rate multiplies the enclosing rate, pitch and volume add
/// to the enclosing shift and gain, and `default` restores the model's own.
fn prosody_scope(scope: &Scope, prosody: &Prosody) -> Scope {
    let controls = scope.controls;
    let rate = match prosody.rate {
        None => controls.rate,
        Some(Setting::Default) => 1.0,
        Some(Setting::Relative(factor)) => controls.rate * factor,
    };
    let pitch = match prosody.pitch {
        None => controls.pitch,
        Some(Setting::Default) => 0.0,
        Some(Setting::Relative(semitones)) => controls.pitch + semitones,
    };
    let gain = match prosody.volume {
        None => scope.gain,
        Some(Volume::Default) => 1.0,
        Some(Volume::Silent) => 0.0,
        Some(Volume::Decibels(decibels)) => scope.gain * 10f64.powf(decibels / 20.0),
    };
    let (duration, tolerance) = (prosody.duration.or(controls.duration), prosody.tolerance.or(controls.tolerance));
    Scope { controls: Controls { rate, pitch, duration, tolerance, ..controls }, gain, ..scope.clone() }
}

/// The engine's pause for a break strength without a time: a prosodic boundary is rendered as
/// silence of a fixed length per strength, and `none` asks for no boundary at all.
fn strength_pause(strength: Strength) -> Option<Duration> {
    let milliseconds = match strength {
        Strength::None => return None,
        Strength::ExtraWeak => 100,
        Strength::Weak => 200,
        Strength::Medium => 400,
        Strength::Strong => 700,
        Strength::ExtraStrong => 1000,
    };
    Some(Duration::from_millis(milliseconds))
}
