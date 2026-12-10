use std::sync::{Arc, Mutex};

use tonic::Status;

use super::setup::Setup;
use super::sources::Book;
use super::ssml::{Code, Item, Scope, SsmlError};
use super::{ssml_status, status};
use crate::markup::{Control, Event, Input, Source};
use crate::{AsyncStream, Error};

/// Translates parsed SSML into engine input. The engine decides what renders; inputs are
/// checked against its `Resolution` as they arrive so errors name their SSML byte, and in
/// manual flush mode they are held until a flush or finish.
pub(super) struct Feeder {
    setup: Arc<Setup>,
    stream: AsyncStream,
    book: Arc<Mutex<Book>>,
    /// How many inputs each open SSML scope produced; they close together with it.
    opened: Vec<usize>,
    held: Vec<Input>,
}

impl Feeder {
    pub fn new(setup: Arc<Setup>, stream: AsyncStream, book: Arc<Mutex<Book>>) -> Self {
        Self { setup, stream, book, opened: Vec::new(), held: Vec::new() }
    }

    pub async fn items(&mut self, items: Vec<Item>) -> Result<(), Status> {
        let inputs = self.inputs(items)?;
        match self.setup.manual_flush {
            true => self.held.extend(inputs),
            false => self.stream.push(inputs).await.map_err(status)?,
        }
        Ok(())
    }

    /// Feeds a whole document: its inputs and the end of the input reach the engine together.
    pub async fn document(&mut self, items: Vec<Item>) -> Result<(), Status> {
        let inputs = self.inputs(items)?;
        self.stream.complete(inputs).await.map_err(status)
    }

    fn inputs(&mut self, items: Vec<Item>) -> Result<Vec<Input>, Status> {
        let (mut inputs, mut offsets) = (Vec::new(), Vec::new());
        for item in items {
            let offset = offset(&item);
            for input in self.translate(item)? {
                inputs.push(input);
                offsets.push(offset);
            }
        }
        self.setup.resolution.check(&inputs).map_err(|error| located(error, &offsets))?;
        Ok(inputs)
    }

    pub async fn flush(&mut self, sequence: u64) -> Result<(), Status> {
        self.release().await?;
        self.stream.flush(sequence).await.map_err(status)
    }

    pub async fn finish(&mut self) -> Result<(), Status> {
        self.release().await?;
        self.stream.finish().await.map_err(status)
    }

    async fn release(&mut self) -> Result<(), Status> {
        let held = std::mem::take(&mut self.held);
        self.stream.push(held).await.map_err(status)
    }

    fn translate(&mut self, item: Item) -> Result<Vec<Input>, Status> {
        let book = Arc::clone(&self.book);
        let mut book = book.lock().expect("source book lock poisoned");
        Ok(match item {
            Item::Text(decoded) => {
                book.append(&decoded);
                vec![Input::Text(decoded.text)]
            }
            Item::Open { scope, source } => {
                let inputs = self.open(scope, source.start)?;
                self.opened.push(inputs.len());
                inputs
            }
            Item::Close { .. } => vec![Input::Close; self.opened.pop().expect("the parser closes only open scopes")],
            Item::Event { event: Event::Mark(name), source } => vec![Input::Event(Event::Mark(book.mark(name, source)))],
            Item::Event { event, source } => {
                if let Event::Break { .. } | Event::Pause { .. } = event {
                    book.breaks.push(source);
                }
                vec![Input::Event(event)]
            }
        })
    }

    /// SSML structure becomes engine input; voice names resolve against the configuration.
    fn open(&self, scope: Scope, offset: usize) -> Result<Vec<Input>, Status> {
        let invalid = |message: String| ssml_status(&SsmlError::new(Code::InvalidArgument, offset, message));
        Ok(match scope {
            Scope::Speak { language } => language.into_iter().map(|language| Input::Open(Control::Language(language))).collect(),
            Scope::Turn { voice, stability } => {
                let voice = match voice {
                    Source::Name(name) => Source::Name(self.setup.voice(&name).ok_or_else(|| invalid(format!("unknown voice: {name}")))?),
                    described => described,
                };
                let stability = stability.map(|stability| Input::Open(Control::Stability(stability)));
                [Input::Open(Control::Voice(voice))].into_iter().chain(stability).collect()
            }
            Scope::Control(control) => vec![Input::Open(control)],
        })
    }
}

fn offset(item: &Item) -> usize {
    match item {
        Item::Text(decoded) => decoded.spans.first().map_or(0, |span| span.source.start),
        Item::Open { source, .. } | Item::Close { source } | Item::Event { source, .. } => source.start,
    }
}

/// Unsupported inputs are reported at the SSML byte they came from.
fn located(error: Error, offsets: &[usize]) -> Status {
    match error {
        Error::Unsupported { input, message } => ssml_status(&SsmlError::new(Code::Unimplemented, offsets[input], message)),
        error => status(error),
    }
}
