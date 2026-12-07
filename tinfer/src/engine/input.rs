use super::request::Request;
use super::timeline::Barrier;
use crate::markup::{Control, Event, Input, Language};
use crate::models::Scope;
use crate::text::Chunker;
use crate::{Error, Result};

/// What closing an open input undoes.
pub(crate) enum Opened {
    /// The scope that applied before it.
    Scope(Scope),
    /// A substitution whose enclosed input started at this input offset.
    Substitute { alias: String, input: usize },
}

impl Request {
    /// Applies inputs in order, only if the stream can render all of them.
    pub fn push(&mut self, inputs: Vec<Input>) -> Result<()> {
        self.resolution.check(&inputs)?;
        let mut depth = self.opened.len();
        for input in &inputs {
            match input {
                Input::Open(_) => depth += 1,
                Input::Close => depth = depth.checked_sub(1).ok_or_else(|| Error::Validation("close without an open input".into()))?,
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
                if !matches!(self.opened.last(), Some(Opened::Substitute { .. })) {
                    self.append(text);
                }
            }
            Input::Open(Control::Voice(voice)) => self.open_scope(Scope { voice, ..self.input_scope.clone() })?,
            Input::Open(Control::Language(Language::Tag(tag))) => {
                let language = self.resolution.language(&tag).expect("checked languages match a model language");
                self.open_scope(Scope { language, ..self.input_scope.clone() })?;
            }
            Input::Open(Control::Substitute(alias)) => self.opened.push(Opened::Substitute { alias, input: self.input_length }),
            Input::Close => match self.opened.pop().expect("closes are checked against opens") {
                Opened::Scope(scope) => self.set_scope(scope)?,
                Opened::Substitute { alias, input } => {
                    let start = self.text.len();
                    self.map.replace(start..start + alias.len(), input..self.input_length);
                    self.append(alias);
                }
            },
            Input::Event(Event::Break { time: Some(time), strength: None }) => self.insert(Barrier::Break(time)),
            Input::Event(Event::Pause { min, max }) => self.insert(Barrier::Break(min + (max - min) / 2)),
            Input::Event(Event::Mark(name)) => self.insert(Barrier::Mark(name)),
            input => unreachable!("check rejects {input:?}: no engine handling, and models cannot declare features yet"),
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
