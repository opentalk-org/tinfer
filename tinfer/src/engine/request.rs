use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;

use super::engine::Delivery;
use super::input::{Opened, Timed};
use super::registry::EntryId;
use super::segment::PreparedUnit;
use super::text_map::TextMap;
use super::timeline::Barrier;
use super::units::Marks;
use crate::markup::Resolution;
use crate::models::{Scope, StepInput, TextInput, Unit};
use crate::text::{Chunker, Input, PreparedChunk};
use crate::{Result, StreamParams};

/// A unit handed to the model and not yet finished.
pub(crate) struct Rendering {
    pub id: u64,
    pub source: Range<usize>,
    /// The scope's gain, applied to the unit's audio.
    pub gain: f64,
}

/// One stream's input and delivery state, owned by the coordinator thread.
pub(crate) struct Request {
    pub id: u64,
    pub entry: EntryId,
    pub text_input: TextInput,
    pub resolution: Resolution,
    /// The scope text renders with now; it changes when a scope barrier is reached.
    pub scope: Scope,
    /// The scope of text pushed next, after every queued barrier.
    pub input_scope: Scope,
    pub opened: Vec<Opened>,
    /// The open duration-controlled span, whose text commits only once it closes.
    pub timed: Option<Timed>,
    pub sample_rate: u32,
    pub params: StreamParams,
    /// The text to render; barrier positions are byte offsets into it.
    pub text: String,
    /// Bytes of text input received; the input that `map` maps rendered text back to.
    pub input_length: usize,
    pub map: TextMap,
    /// Bytes of `text` already handed to the model.
    pub committed: usize,
    pub events: VecDeque<(usize, Barrier)>,
    pub marks: Marks,
    /// Units handed to the model; also the next unit id.
    pub text_index: u64,
    pub output_index: u64,
    /// Utterance clock in model samples, including inserted silence.
    pub samples: u64,
    pub in_flight: bool,
    /// The model session is open; it is closed exactly once, never while a step is in flight.
    pub session_open: bool,
    pub forced: bool,
    pub finished: bool,
    /// The last commit was not triggered by length, so no more text is expected for now.
    pub input_ended: bool,
    /// The model was told that input ended and has received no units since.
    pub sent_end: bool,
    /// The model answered `NeedsInput` and is stepped again only with more input or its end.
    pub waiting: bool,
    /// Cancelled or failed: the stream renders nothing more and waits to be closed.
    pub cancelled: bool,
    pub deadline: Option<Instant>,
    pub batch_at: Option<Instant>,
    /// Committed chunks waiting for the model's tokens; empty between dispatches.
    pub chunks: Vec<PreparedChunk>,
    /// `chunks` are with the tokenizer; nothing more commits until their tokens return.
    pub tokenizing: bool,
    /// Tokenized units waiting for delivery, each within the model's token limit.
    pub prepared: VecDeque<PreparedUnit>,
    pub rendering: VecDeque<Rendering>,
    pub created_at: Instant,
    pub start_time: Option<Instant>,
    pub collected_time: Duration,
    pub chunker: Chunker,
    pub output: Sender<Delivery>,
}

impl Request {
    pub fn new(
        id: u64,
        entry: EntryId,
        text_input: TextInput,
        resolution: Resolution,
        scope: Scope,
        sample_rate: u32,
        params: StreamParams,
        output: Sender<Delivery>,
    ) -> Result<Self> {
        Ok(Self {
            id,
            entry,
            text_input,
            chunker: Chunker::new(&scope.language)?,
            resolution,
            input_scope: scope.clone(),
            opened: Vec::new(),
            timed: None,
            scope,
            sample_rate,
            params,
            text: String::new(),
            input_length: 0,
            map: TextMap::default(),
            committed: 0,
            events: VecDeque::new(),
            marks: Marks::default(),
            text_index: 0,
            output_index: 0,
            samples: 0,
            in_flight: false,
            session_open: true,
            forced: false,
            finished: false,
            input_ended: false,
            sent_end: false,
            waiting: false,
            cancelled: false,
            deadline: None,
            batch_at: None,
            chunks: Vec::new(),
            tokenizing: false,
            prepared: VecDeque::new(),
            rendering: VecDeque::new(),
            created_at: Instant::now(),
            start_time: None,
            collected_time: Duration::ZERO,
            output,
        })
    }

    /// Adds text to render. Whitespace is kept because streaming clients send separators as
    /// their own appends.
    pub fn append(&mut self, text: String) {
        if !text.trim().is_empty() {
            // The deadline measures silence, so text that keeps arriving keeps pushing it back.
            self.deadline = Some(Instant::now() + self.params.timeout);
            self.input_ended = false;
        }
        self.text.push_str(&text);
    }

    /// Uncommitted whitespace produces no audio, so it does not keep a stream open.
    pub fn drained(&self) -> bool {
        self.text[self.committed..].trim().is_empty()
    }

    /// No text is left before the next event.
    pub fn run_drained(&self) -> bool {
        self.text[self.committed..self.limit()].trim().is_empty()
    }

    pub fn idle(&self) -> bool {
        self.rendering.is_empty() && self.drained() && self.events.is_empty()
    }

    pub fn finish(&mut self) {
        self.forced = true;
        self.finished = true;
        if self.idle() {
            let _ = self.output.send(Delivery::End(true));
        }
    }

    /// The stream's only work is starting new units, so it may wait for a batch window.
    pub fn starting(&self) -> bool {
        self.rendering.is_empty()
    }

    /// Every committed unit is delivered and nothing more arrives before the client sends it.
    pub fn end_of_input(&self) -> bool {
        self.prepared.is_empty() && self.run_drained() && (self.input_ended || !self.events.is_empty())
    }

    /// Emits reached events and commits pending text into `chunks` when its trigger fires.
    pub fn plan(&mut self, now: Instant) -> Result<()> {
        if self.cancelled || self.in_flight {
            return Ok(());
        }
        self.pass_silent();
        self.emit_events();
        let can_commit = match self.text_input {
            TextInput::Sentences => self.prepared.is_empty() && self.rendering.is_empty(),
            TextInput::Incremental => self.prepared.is_empty(),
        } && !self.tokenizing;
        if can_commit {
            self.commit(now)?;
        }
        Ok(())
    }

    /// Whether the stream has work for the model, once its committed chunks are tokenized.
    pub fn ready(&self) -> bool {
        !self.cancelled
            && !self.in_flight
            && (self.deliverable() || (!self.rendering.is_empty() && (!self.waiting || self.end_of_input())))
    }

    fn commit(&mut self, now: Instant) -> Result<()> {
        let expired = self.deadline.is_some_and(|deadline| deadline <= now);
        if self.run_drained() {
            if self.forced || expired {
                self.input_ended = true;
            }
            self.forced = false;
            if self.drained() && self.input_ended {
                self.deadline = None;
            }
            return Ok(());
        }
        let limit = self.limit();
        let pending = &self.text[self.committed..limit];
        // Text before an event is complete: the event cannot take effect until it renders.
        // A finished stream sends no more text, however many runs its events split it into.
        let input = match (self.forced || self.finished || !self.events.is_empty(), expired) {
            (true, _) => Input::Ended,
            (false, true) => Input::Paused,
            (false, false) => Input::Open,
        };
        let whole = || vec![PreparedChunk { text: pending.to_owned(), source: self.committed..limit }];
        let chunks = match (self.text_input, self.scope.controls.duration) {
            (TextInput::Sentences, None) => self.chunker.prepare(pending, self.committed, input),
            // A duration is fitted to the whole span, so its text stays one chunk.
            (TextInput::Sentences, Some(_)) if input == Input::Open => Vec::new(),
            (TextInput::Sentences, Some(_)) => whole(),
            // An incremental model takes text as it arrives.
            (TextInput::Incremental, _) => whole(),
        };
        let Some(last) = chunks.last() else {
            // A pause with nothing to give up is over; the next text starts a new one.
            if expired {
                self.deadline = None;
            }
            return Ok(());
        };
        self.forced = false;
        self.input_ended = input != Input::Open && last.source.end == limit;
        self.chunks = chunks;
        Ok(())
    }

    /// Units the stream's next step hands the model: a sentence model takes one at a time.
    pub fn starting_units(&self) -> usize {
        match (self.deliverable(), self.text_input) {
            (false, _) => 0,
            (true, TextInput::Sentences) => 1,
            (true, TextInput::Incremental) => self.prepared.iter().filter(|unit| !unit.tokens.is_empty()).count(),
        }
    }

    fn deliverable(&self) -> bool {
        match self.text_input {
            TextInput::Sentences => !self.prepared.is_empty() && self.rendering.is_empty(),
            TextInput::Incremental => !self.prepared.is_empty(),
        }
    }

    /// Builds the stream's next step from every deliverable chunk.
    pub fn step(&mut self, now: Instant) -> StepInput {
        let mut units = Vec::new();
        while self.deliverable() {
            let unit = self.prepared.pop_front().expect("deliverable request has prepared text");
            self.committed = unit.source.end;
            if unit.tokens.is_empty() {
                continue;
            }
            let id = self.text_index;
            self.text_index += 1;
            self.rendering.push_back(Rendering { id, source: unit.source, gain: self.scope.gain });
            units.push(Unit { id, text: unit.text, scope: self.scope.clone(), styles: unit.styles, cues: unit.cues, tokens: unit.tokens });
        }
        if !units.is_empty() {
            self.start_time = Some(now);
            self.batch_at = None;
            self.collected_time = Duration::ZERO;
            // While more text is expected, the timeout eventually ends the input for models that read ahead.
            self.deadline = (!self.drained() || !self.input_ended).then(|| now + self.params.timeout);
        }
        self.in_flight = true;
        self.waiting = false;
        let end_of_input = self.end_of_input();
        self.sent_end = end_of_input || (self.sent_end && units.is_empty());
        StepInput { stream: self.id, units, end_of_input }
    }

    pub fn priority(&self, now: Instant) -> u128 {
        let first_audio = (self.output_index == 0) as u128 * 2_000_000_000_000_000_000;
        let realtime =
            self.start_time.is_some_and(|start| now.duration_since(start) > self.collected_time) as u128 * 1_000_000_000_000_000_000;
        first_audio + realtime + now.duration_since(self.created_at).as_nanos()
    }
}
