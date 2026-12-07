use std::sync::{Arc, Mutex};
use std::time::Duration;

use tonic::Status;

use super::setup::Setup;
use super::sources::{Book, Marker};
use super::ssml::{Code, Decoded, Event, Item, Language, Scope, Span, SsmlError};
use super::{ssml_status, status};
use crate::AsyncStream;

/// An item checked against the configuration and ready for the engine.
enum Command {
    Text(String),
    Scope { voice: String, language: String },
    Mark(String),
    Break { mark: String, time: Duration },
}

/// The voice and language that apply to text, and the speaker of the open turn.
#[derive(Clone)]
struct State {
    voice: String,
    language: String,
    speaker: Option<String>,
}

/// What closing an open scope does.
enum Opened {
    Nothing,
    Restore(State),
    /// A `sub` speaks its alias in place of its text, which maps to the whole element.
    Substitute {
        alias: String,
        start: usize,
    },
}

/// Hands parsed SSML to the engine stream. Every item of a batch is checked before any
/// is applied; in manual flush mode commands are held until a flush or finish.
pub(super) struct Feeder {
    setup: Arc<Setup>,
    stream: AsyncStream,
    book: Arc<Mutex<Book>>,
    state: State,
    opened: Vec<Opened>,
    held: Vec<Command>,
}

impl Feeder {
    pub fn new(setup: Arc<Setup>, stream: AsyncStream, book: Arc<Mutex<Book>>) -> Self {
        let state = State { voice: setup.default_voice.clone(), language: setup.info.default_language.clone(), speaker: None };
        Self { setup, stream, book, state, opened: Vec::new(), held: Vec::new() }
    }

    pub async fn items(&mut self, items: Vec<Item>) -> Result<(), Status> {
        let mut commands = Vec::new();
        for item in items {
            self.command(item, &mut commands)?;
        }
        match self.setup.manual_flush {
            true => self.held.extend(commands),
            false => {
                for command in commands {
                    self.apply(command).await?;
                }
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

    fn command(&mut self, item: Item, commands: &mut Vec<Command>) -> Result<(), Status> {
        match item {
            Item::Text(_) if matches!(self.opened.last(), Some(Opened::Substitute { .. })) => {}
            Item::Text(decoded) => self.text(decoded, commands),
            Item::Open { scope, source } => {
                let speak = matches!(scope, Scope::Speak { .. });
                let opened = self.open(scope, source.start)?;
                if speak || matches!(opened, Opened::Restore(_)) {
                    commands.push(self.scope());
                }
                self.opened.push(opened);
            }
            Item::Close { source } => match self.opened.pop().expect("the parser closes only open scopes") {
                Opened::Nothing => {}
                Opened::Restore(state) => {
                    self.state = state;
                    commands.push(self.scope());
                }
                Opened::Substitute { alias, start } => {
                    let span = Span { text: 0..alias.len(), source: start..source.end, exact: false };
                    self.text(Decoded { text: alias, spans: vec![span] }, commands);
                }
            },
            Item::Event { event, source } => {
                let mut book = self.book.lock().expect("source book lock poisoned");
                let mut pause = |time: Duration| Command::Break { mark: book.marker(Marker::Break(time), source.clone()), time };
                commands.push(match event {
                    Event::Break { time: Some(time), strength: None } => pause(time),
                    Event::Pause { min, max } => pause(min + (max - min) / 2),
                    Event::Mark(name) => Command::Mark(book.marker(Marker::Mark(name), source.clone())),
                    Event::Break { .. } => return Err(unimplemented(source.start, "ssml.break.strength: boundary strengths")),
                    Event::Audio { .. } => return Err(unimplemented(source.start, "ssml.audio: inserted audio")),
                    Event::Lexicon { .. } => return Err(unimplemented(source.start, "ssml.lexicon: pronunciation lexicons")),
                    Event::Do(_) => return Err(unimplemented(source.start, "tts.do: vocalizations and sound effects")),
                });
            }
        }
        Ok(())
    }

    fn scope(&self) -> Command {
        Command::Scope { voice: self.state.voice.clone(), language: self.state.language.clone() }
    }

    fn text(&self, decoded: Decoded, commands: &mut Vec<Command>) {
        if decoded.text.is_empty() {
            return;
        }
        self.book.lock().expect("source book lock poisoned").append(&decoded);
        commands.push(Command::Text(decoded.text));
    }

    /// Applies a scope's settings and says what its end tag restores.
    fn open(&mut self, scope: Scope, offset: usize) -> Result<Opened, Status> {
        let previous = Opened::Restore(self.state.clone());
        match scope {
            Scope::Speak { language } => {
                self.state.language = self.language(language, offset)?;
                return Ok(Opened::Nothing);
            }
            Scope::Paragraph | Scope::Sentence => return Ok(Opened::Nothing),
            Scope::Voice { stability: Some(_), .. } => return Err(unimplemented(offset, "voice tts:stability")),
            Scope::Voice { .. } if self.state.speaker.is_some() => return Err(unimplemented(offset, "voice switches inside tts:turn")),
            Scope::Voice { name, .. } => {
                self.state.voice = self.setup.voice(&name).ok_or_else(|| invalid(offset, format!("unknown voice: {name}")))?;
            }
            Scope::Lang { language } => self.state.language = self.language(language, offset)?,
            Scope::Turn { speaker } => {
                let voice = self
                    .setup
                    .speakers
                    .get(&speaker)
                    .ok_or_else(|| invalid(offset, format!("tts:turn speaker is not a Config.speakers alias: {speaker}")))?;
                self.state.voice = voice.clone();
                self.state.speaker = Some(speaker);
            }
            Scope::Sub { alias } => return Ok(Opened::Substitute { alias, start: offset }),
            Scope::Prosody(prosody) if prosody.duration.is_some() => return Err(unimplemented(offset, "ssml.prosody.duration")),
            Scope::Prosody(_) => return Err(unimplemented(offset, "ssml.prosody: rate, pitch and volume")),
            Scope::Emphasis(_) => return Err(unimplemented(offset, "ssml.emphasis")),
            Scope::Lookup { .. } => return Err(unimplemented(offset, "ssml.lookup: pronunciation lexicons")),
            Scope::SayAs { .. } => return Err(unimplemented(offset, "ssml.say-as")),
            Scope::Phoneme { .. } => return Err(unimplemented(offset, "ssml.phoneme")),
            Scope::Style(_) => return Err(unimplemented(offset, "tts.style")),
            Scope::Normalize(_) => return Err(unimplemented(offset, "tts.normalize")),
            Scope::Options { schema, .. } => return Err(unimplemented(offset, format!("tts.options: no provider options for {schema}"))),
            Scope::Native { dialect } => return Err(unimplemented(offset, format!("tts.native: no native dialect {dialect}"))),
        }
        Ok(previous)
    }

    fn language(&self, language: Language, offset: usize) -> Result<String, Status> {
        match language {
            Language::Detect => Err(unimplemented(offset, "language detection (xml:lang=\"und\")")),
            Language::Tag(tag) => self
                .setup
                .language(&tag)
                .ok_or_else(|| unimplemented(offset, format!("model {} does not support language {tag}", self.setup.model))),
        }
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

fn unimplemented(offset: usize, feature: impl Into<String>) -> Status {
    ssml_status(&SsmlError::new(Code::Unimplemented, offset, format!("not supported: {}", feature.into())))
}

fn invalid(offset: usize, message: String) -> Status {
    ssml_status(&SsmlError::new(Code::InvalidArgument, offset, message))
}
