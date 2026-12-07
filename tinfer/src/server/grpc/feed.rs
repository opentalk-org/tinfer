use std::sync::{Arc, Mutex};
use std::time::Duration;

use tonic::Status;

use super::setup::Setup;
use super::sources::{Book, Marker};
use super::ssml::{Item, SsmlError};
use super::{ssml_status, status};
use crate::AsyncStream;

/// An item checked against the configuration and ready for the engine.
enum Command {
    Text(String),
    Scope { voice: String, language: String },
    Mark(String),
    Break { mark: String, time: Duration },
}

/// Hands parsed SSML to the engine stream. Items are validated as they arrive; in manual
/// flush mode they are held until a flush or finish.
pub(super) struct Feeder {
    setup: Arc<Setup>,
    stream: AsyncStream,
    book: Arc<Mutex<Book>>,
    held: Vec<Command>,
}

impl Feeder {
    pub fn new(setup: Arc<Setup>, stream: AsyncStream, book: Arc<Mutex<Book>>) -> Self {
        Self { setup, stream, book, held: Vec::new() }
    }

    pub async fn items(&mut self, items: Vec<Item>) -> Result<(), Status> {
        for item in items {
            let command = self.command(item)?;
            match self.setup.manual_flush {
                true => self.held.push(command),
                false => self.apply(command).await?,
            }
        }
        Ok(())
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
        for command in std::mem::take(&mut self.held) {
            self.apply(command).await?;
        }
        Ok(())
    }

    fn command(&self, item: Item) -> Result<Command, Status> {
        let mut book = self.book.lock().expect("source book lock poisoned");
        Ok(match item {
            Item::Text(decoded) => {
                book.append(&decoded);
                Command::Text(decoded.text)
            }
            Item::Scope { voice, language, offset } => {
                let voice = match voice {
                    Some(name) => self.setup.voice(&name).ok_or_else(|| {
                        ssml_status(&SsmlError {
                            code: super::ssml::Code::InvalidArgument,
                            offset,
                            message: format!("unknown voice: {name}"),
                        })
                    })?,
                    None => self.setup.default_voice.clone(),
                };
                let language = self.setup.language(&language).ok_or_else(|| {
                    let message = format!("model {} does not support language: {language}", self.setup.model);
                    ssml_status(&SsmlError { code: super::ssml::Code::Unimplemented, offset, message })
                })?;
                Command::Scope { voice, language }
            }
            Item::Mark { name, source } => Command::Mark(book.marker(Marker::Mark(name), source)),
            Item::Break { time, source } => Command::Break { mark: book.marker(Marker::Break(time), source), time },
        })
    }

    async fn apply(&self, command: Command) -> Result<(), Status> {
        let result = match command {
            Command::Text(text) => self.stream.add_text(&text).await,
            Command::Scope { voice, language } => self.stream.set_scope(&voice, &language).await,
            Command::Mark(mark) => self.stream.add_mark(&mark).await,
            Command::Break { mark, time } => match self.stream.add_mark(&mark).await {
                Ok(()) => self.stream.add_break(time).await,
                Err(error) => Err(error),
            },
        };
        result.map_err(status)
    }
}
