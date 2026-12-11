use std::ops::Range;
use std::sync::{Arc, Mutex};

use tonic::Status;

use super::pb;
use super::pb::output_event::Event;
use super::setup::{Setup, Timing};
use super::sources::{Book, source_range};
use crate::audio::AudioEncoder;
use crate::{AlignmentItem, AudioChunk, StreamEvent};

/// Turns engine events into protocol output for one utterance.
pub(super) struct Writer {
    setup: Arc<Setup>,
    book: Arc<Mutex<Book>>,
    encoder: AudioEncoder,
    /// A word or phoneme that ended its audio window may continue in the next one.
    held: Option<pb::Annotation>,
    end_us: u64,
    /// Breaks reported so far, which index the book's breaks.
    breaks: usize,
}

impl Writer {
    pub fn new(setup: Arc<Setup>, book: Arc<Mutex<Book>>) -> Result<Self, Status> {
        let encoder = AudioEncoder::new(setup.format, setup.info.sample_rate).map_err(audio_status)?;
        Ok(Self { setup, book, encoder, held: None, end_us: 0, breaks: 0 })
    }

    /// Output for one engine event; returns whether the utterance ended.
    pub fn event(&mut self, event: StreamEvent, output: &mut Vec<Event>) -> Result<bool, Status> {
        match event {
            StreamEvent::Audio(chunk) => {
                let audio = self.encoder.push(&chunk.audio).map_err(audio_status)?;
                let samples = chunk.audio.len() as u64;
                self.end_us = self.end_us.max(chunk.start_us + samples * 1_000_000 / u64::from(chunk.sample_rate));
                if !audio.is_empty() {
                    output.push(Event::Audio(audio.to_vec()));
                }
                if let Some(timing) = self.setup.timing {
                    let items = self.timings(timing, &chunk);
                    annotate(output, timing.kind, timing.provenance, items);
                }
            }
            StreamEvent::Mark { name, at_us } => {
                let book = self.book.lock().expect("source book lock poisoned");
                let (mark, source) = &book.marks[name.parse::<usize>().expect("engine marks are named by book index")];
                annotate(output, "mark", COMPILER, vec![point(mark.clone(), at_us, None, source)]);
            }
            StreamEvent::Break { at_us, duration } => {
                let book = self.book.lock().expect("source book lock poisoned");
                let source = &book.breaks[self.breaks];
                self.breaks += 1;
                if self.setup.breaks {
                    let value = format!("{}ms", duration.as_millis());
                    annotate(output, "break", COMPILER, vec![point(value, at_us, Some(at_us + duration.as_micros() as u64), source)]);
                }
            }
            StreamEvent::Flushed(sequence) => output.push(Event::Flushed(sequence)),
            StreamEvent::End { finished: false } => {}
            StreamEvent::End { finished: true } => {
                let tail = self.encoder.finish().map_err(audio_status)?;
                if !tail.is_empty() {
                    output.push(Event::Audio(tail.to_vec()));
                }
                if let Some(timing) = self.setup.timing {
                    annotate(output, timing.kind, timing.provenance, self.held.take().into_iter().collect());
                }
                output.push(Event::End(pb::End {
                    duration_us: Some(self.end_us),
                    completion_evidence: "generated".into(),
                    ..Default::default()
                }));
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Final annotations for a chunk. Unless the model gives every item whole, an item cut at a
    /// window boundary reappears first in the next chunk and is merged, so a chunk's last item
    /// waits for the next chunk. An item still being said goes without an end. Words and characters are identified by their source bytes;
    /// a word's phonemes share its sources, so they must also meet within one model frame.
    fn timings(&mut self, timing: Timing, chunk: &AudioChunk) -> Vec<pb::Annotation> {
        let items = chunk.alignment.as_ref().map(|alignment| alignment.items.as_slice()).unwrap_or_default();
        let book = self.book.lock().expect("source book lock poisoned");
        let mut annotations =
            items.iter().filter(|item| spoken(timing.kind, item)).map(|item| timed(item, chunk, &book)).collect::<Vec<_>>();
        if chunk.alignment.as_ref().is_some_and(|alignment| alignment.whole) {
            return annotations;
        }
        let mut ready = Vec::new();
        if let Some(held) = self.held.take() {
            match annotations.first_mut() {
                Some(first) if continues(timing.kind, &held, first) => {
                    first.start_us = held.start_us;
                }
                _ => ready.push(held),
            }
        }
        self.held = annotations.pop();
        ready.extend(annotations);
        ready
    }
}

const FRAME_US: u64 = 25_000;

/// What the SSML compiler placed on the clock itself, as opposed to what a model timed.
const COMPILER: &str = "compiler";

fn continues(kind: &str, held: &pb::Annotation, next: &pb::Annotation) -> bool {
    let same = held.value == next.value && held.sources == next.sources;
    let gap = next.start_us.unwrap_or_default().abs_diff(held.end_us.unwrap_or_default());
    same && (kind != "phoneme" || gap <= FRAME_US)
}

/// Alignment also reports the punctuation and whitespace between words; they are not spoken units.
fn spoken(kind: &str, item: &AlignmentItem) -> bool {
    match kind {
        "word" => item.item.chars().any(char::is_alphanumeric),
        _ => !item.item.trim().is_empty(),
    }
}

fn timed(item: &AlignmentItem, chunk: &AudioChunk, book: &Book) -> pb::Annotation {
    pb::Annotation {
        value: item.item.clone(),
        start_us: Some(chunk.start_us + item.start_ms * 1_000),
        end_us: (!item.open).then_some(chunk.start_us + item.end_ms * 1_000),
        sources: book.ranges(item.span.clone()),
        ..Default::default()
    }
}

/// An element placed on the utterance clock by the engine.
fn point(value: String, start_us: u64, end_us: Option<u64>, source: &Range<usize>) -> pb::Annotation {
    pb::Annotation {
        value,
        start_us: Some(start_us),
        end_us,
        sources: vec![source_range(source)],
        ..Default::default()
    }
}

/// Every time the server reports is on the utterance's clock.
fn annotate(output: &mut Vec<Event>, kind: &str, provenance: &str, items: Vec<pb::Annotation>) {
    if !items.is_empty() {
        output.push(Event::Annotations(pb::Annotations { items, kind: kind.into(), provenance: provenance.into(), time_origin: "utterance".into() }));
    }
}

fn audio_status(error: crate::audio::AudioError) -> Status {
    Status::internal(format!("audio encoding failed: {error}"))
}
