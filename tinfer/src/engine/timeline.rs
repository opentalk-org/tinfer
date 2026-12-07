use std::ops::Range;
use std::time::Duration;

use super::engine::Delivery;
use super::request::Request;
use crate::models::Scope;
use crate::text::Chunker;
use crate::{Alignment, AudioChunk};

/// A point in the input that text never crosses: everything before it is rendered and
/// delivered before it takes effect.
pub(crate) enum Event {
    Break(Duration),
    Mark(String),
    /// Acknowledged with `Flushed` once the audio before it is delivered.
    Flush(u64),
    /// Text after it renders with this voice and language, split by its language's segmenter.
    Scope(Scope, Chunker),
}

impl Request {
    /// Anchors an event at the current end of the input.
    pub fn insert(&mut self, event: Event) {
        self.events.push_back((self.text.len(), event));
    }

    /// End of the text run that may be committed now; later text waits for the next event.
    pub fn limit(&self) -> usize {
        self.events.front().map_or(self.text.len(), |(at, _)| *at)
    }

    /// Emits the events reached once all text before them is delivered.
    pub fn emit_events(&mut self) {
        let mut emitted = false;
        while self.prepared.is_empty() && self.rendering.is_empty() && self.run_drained() {
            let Some((at, event)) = self.events.pop_front() else { break };
            self.committed = at;
            emitted = true;
            match event {
                Event::Break(duration) => {
                    let samples = (duration.as_secs_f64() * f64::from(self.sample_rate)).round() as usize;
                    if samples > 0 {
                        self.emit_audio(vec![0.0; samples], at..at, None);
                    }
                }
                Event::Mark(name) => {
                    let _ = self.output.send(Delivery::Mark { name, at_us: self.clock_us() });
                }
                Event::Flush(sequence) => {
                    let _ = self.output.send(Delivery::Flushed(sequence));
                }
                Event::Scope(scope, chunker) => {
                    self.scope = scope;
                    self.chunker = chunker;
                }
            }
        }
        if emitted && self.idle() {
            let _ = self.output.send(Delivery::End(self.finished));
        }
    }

    /// Sends audio positioned on the utterance clock and advances the clock past it.
    pub fn emit_audio(&mut self, audio: Vec<f32>, source: Range<usize>, alignment: Option<Alignment>) {
        let samples = audio.len() as u64;
        self.collected_time += Duration::from_secs_f64(samples as f64 / f64::from(self.sample_rate));
        let _ = self.output.send(Delivery::Chunk(AudioChunk {
            audio,
            sample_rate: self.sample_rate,
            chunk_index: self.output_index,
            source,
            start_us: self.clock_us(),
            alignment,
        }));
        self.output_index += 1;
        self.samples += samples;
    }

    fn clock_us(&self) -> u64 {
        self.samples * 1_000_000 / u64::from(self.sample_rate)
    }
}
