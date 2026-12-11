use super::request::Request;
use super::timeline::Barrier;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::markup::{Action, Control, Event, Input, Language, Prosody, Setting, Source, Style, Volume};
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
        let waiting = self.events.iter().map(|(_, barrier)| match barrier {
            Barrier::Break(duration) => *duration,
            Barrier::Mark(_) | Barrier::Flush(_) | Barrier::Scope(..) => Duration::ZERO,
        });
        let coming = inputs.iter().map(|input| match input {
            Input::Event(Event::Break { time }) => time.unwrap_or(SENTENCE_BREAK),
            Input::Event(Event::Pause { max, .. }) => *max,
            _ => Duration::ZERO,
        });
        if waiting.chain(coming).sum::<Duration>() > MAX_SILENCE {
            return Err(Error::Validation(format!("breaks waiting to be rendered are limited to {}s", MAX_SILENCE.as_secs())));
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
            Input::Open(Control::Voice(Source::Name(voice))) => self.open_scope(Scope { voice, ..self.input_scope.clone() })?,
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
            Input::Open(Control::Style(Style { source: Source::Name(name), strength })) => {
                self.opened.push(Opened::Styles(self.marks.input.clone()));
                self.marks.input.push(Styling { name, strength });
                self.marks.pending.push_back(Cue { at: self.text.len(), mark: Mark::Styles(self.marks.input.clone()) });
            }
            Input::Event(Event::Action(Action::Name(name))) => self.marks.pending.push_back(Cue { at: self.text.len(), mark: Mark::Action(name) }),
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
            Input::Event(Event::Break { time }) => self.insert(Barrier::Break(time.unwrap_or(SENTENCE_BREAK))),
            Input::Event(Event::Pause { min, max }) => {
                // Pauses of one length in a row sound made; the clock's sub-second part is
                // as even a draw over the range as any, and nothing else here needs one.
                let share = f64::from(SystemTime::now().duration_since(UNIX_EPOCH).expect("the clock is past 1970").subsec_nanos()) / 1e9;
                self.insert(Barrier::Break(min + (max - min).mul_f64(share)));
            }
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
    let duration = prosody.duration.or(controls.duration);
    Scope { controls: Controls { rate, pitch, duration, ..controls }, gain, ..scope.clone() }
}

/// The silence of a break that names no time: what a speaker leaves between sentences.
const SENTENCE_BREAK: Duration = Duration::from_millis(700);

/// The silence one stream may have waiting. Breaks in a row are rendered at once and whole,
/// so without a limit a text of nothing but breaks takes memory without end.
const MAX_SILENCE: Duration = Duration::from_secs(300);
