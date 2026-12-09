//! A stream's committed text on its way to the model: tokenized chunks become units within the
//! model's limit, and text the model has no tokens for is passed over as rendered silence.

use std::collections::VecDeque;
use std::time::Instant;

use super::engine::Delivery;
use super::request::Request;
use super::segment::{PreparedUnit, segment};
use crate::models::{Cue, Mark, Styling, TextInput, Token};
use crate::text::{Input, PreparedChunk, SENTENCE_END};
use crate::{Error, Result};

/// What the markup asks for at points of the text without cutting it there: styles that
/// open and close, and vocalizations.
#[derive(Default)]
pub(crate) struct Marks {
    /// Those inside text not yet tokenized, at byte offsets into the stream's text.
    pub pending: VecDeque<Cue>,
    /// The styles open at the end of the input.
    pub input: Vec<Styling>,
    /// The styles open where the text tokenized so far ends.
    open: Vec<Styling>,
    /// For each chunk with the tokenizer, the styles open at its start and its cues.
    pub chunks: Vec<(Vec<Styling>, Vec<Cue>)>,
}

impl Marks {
    /// The styles open where `chunk` starts and the cues inside it, at offsets into its text.
    /// A cue at the chunk's end belongs to the text after it, unless the run ends there, at
    /// `limit`; one that came after its place was tokenized opens the next chunk.
    pub fn take(&mut self, chunk: &PreparedChunk, limit: usize) -> (Vec<Styling>, Vec<Cue>) {
        let count = self.pending.partition_point(|cue| cue.at < chunk.source.end || chunk.source.end == limit && cue.at == limit);
        let cues = self.pending.drain(..count).map(|cue| Cue { at: cue.at.saturating_sub(chunk.source.start).min(chunk.text.len()), ..cue });
        let cues = cues.collect::<Vec<_>>();
        let after = styles_after(&self.open, &cues);
        (std::mem::replace(&mut self.open, after), cues)
    }
}

/// The styles open after `cues`, when `open` were before them.
fn styles_after(open: &[Styling], cues: &[Cue]) -> Vec<Styling> {
    let changed = cues.iter().rev().find_map(|cue| match &cue.mark {
        Mark::Styles(styles) => Some(styles.clone()),
        Mark::Action(_) => None,
    });
    changed.unwrap_or_else(|| open.to_vec())
}

/// Whether `text` ends where a sentence does.
fn closes_sentence(text: &str) -> bool {
    text.trim_end().ends_with(|last| SENTENCE_END.contains(last))
}

impl Request {
    /// Commits pending text into `chunks` when its trigger fires.
    pub(super) fn commit(&mut self, now: Instant) -> Result<()> {
        let expired = self.deadline.is_some_and(|deadline| deadline <= now);
        let limit = self.limit();
        if self.run_drained() {
            // An incremental model holds words back until it knows what follows them, so a
            // pause ends its input only where a sentence ends.
            let paused = expired && (self.text_input == TextInput::Sentences || closes_sentence(&self.text[..limit]));
            if self.forced || paused {
                self.input_ended = true;
                (self.group, self.fresh) = (self.committed, true);
            }
            self.forced = false;
            if (self.drained() && self.input_ended) || (expired && !paused) {
                self.deadline = None;
            }
            return Ok(());
        }
        let pending = &self.text[self.committed..limit];
        // Text before an event is complete: the event cannot take effect until it renders.
        // A finished stream sends no more text, however many runs its events split it into.
        let input = match (self.forced || self.finished || !self.events.is_empty(), expired) {
            (true, _) => Input::Ended,
            (false, true) => Input::Paused,
            (false, false) => Input::Open,
        };
        let whole = || vec![PreparedChunk { text: pending.to_owned(), source: self.committed..limit, continues: false }];
        let reaches = |chunks: &[PreparedChunk]| input != Input::Open && chunks.last().is_some_and(|last| last.source.end == limit);
        let (chunks, ended) = match (self.text_input, self.scope.controls.duration) {
            (TextInput::Sentences, None) => {
                let chunks = self.chunker.prepare(pending, self.committed, input);
                let ended = reaches(&chunks);
                (chunks, ended)
            }
            // A duration is fitted to the whole span, so its text stays one chunk.
            (TextInput::Sentences, Some(_)) if input == Input::Open => (Vec::new(), false),
            (TextInput::Sentences, Some(_)) => (whole(), true),
            (TextInput::Incremental, _) => self.pieces(limit, input),
        };
        if chunks.is_empty() {
            // A pause with nothing to give up is over; the next text starts a new one.
            if expired {
                self.deadline = None;
            }
            return Ok(());
        }
        self.forced = false;
        self.input_ended = ended;
        self.chunks = chunks;
        Ok(())
    }

    /// What an incremental model takes of the text up to `limit` now, and whether that ends
    /// the input: whole words as they arrive, in the chunks of sentences a sentence model
    /// gets, each told apart by the piece that starts it.
    fn pieces(&mut self, limit: usize, input: Input) -> (Vec<PreparedChunk>, bool) {
        let pending = &self.text[self.committed..limit];
        let closed = input == Input::Ended || (input == Input::Paused && closes_sentence(pending));
        // A word still arriving waits for the whitespace that ends it.
        let last_space = pending.char_indices().rev().find(|(_, character)| character.is_whitespace());
        let end = if closed { limit } else { self.committed + last_space.map_or(0, |(at, space)| at + space.len_utf8()) };
        if self.text[self.committed..end].trim().is_empty() {
            return (Vec::new(), false);
        }
        let chunks = self.chunker.prepare(&self.text[self.group..end], self.group, if closed { Input::Ended } else { Input::Open });
        let ends = chunks.iter().map(|chunk| chunk.source.end);
        // A sentence is known to have ended only once the next one starts, which may be
        // after its last words were taken.
        let fresh = self.fresh || ends.clone().any(|cut| cut <= self.committed);
        let cuts = ends.filter(|cut| *cut > self.committed && *cut < end).collect::<Vec<_>>();
        let spans = [self.committed].into_iter().chain(cuts.iter().copied()).zip(cuts.iter().copied().chain([end]));
        let pieces = spans
            .enumerate()
            .map(|(index, (from, to))| PreparedChunk { text: self.text[from..to].to_owned(), source: from..to, continues: index == 0 && !fresh })
            .collect();
        self.group = chunks.last().map_or(self.group, |chunk| chunk.source.end);
        self.fresh = self.group == end;
        (pieces, closed)
    }

    /// Takes the tokens of every committed chunk, in order, and queues the chunks as units; a
    /// unit that starts the model waits for others to batch with until `batch_at`. A duration
    /// is fitted to one unit, so its span fails when it needs more.
    pub fn accept(&mut self, tokens: Vec<Vec<Token>>, max_tokens: usize, batch_at: Instant) -> Result<()> {
        self.batch_at = Some(batch_at);
        let chunks = std::mem::take(&mut self.chunks);
        let marks = std::mem::take(&mut self.marks.chunks);
        assert_eq!(chunks.len(), tokens.len(), "one token list per committed chunk");
        for ((chunk, tokens), (styles, cues)) in chunks.into_iter().zip(tokens).zip(marks) {
            if self.scope.controls.duration.is_some() && tokens.len() > max_tokens {
                return Err(Error::Validation(format!(
                    "ssml.prosody.duration: the enclosed text takes {} tokens, more than the {max_tokens} one unit holds",
                    tokens.len()
                )));
            }
            let start = chunk.source.start;
            let mut units = match tokens.is_empty() {
                true => vec![PreparedUnit { text: chunk.text, source: chunk.source, continues: chunk.continues, tokens, styles: Vec::new(), cues: Vec::new() }],
                false => segment(chunk, tokens, max_tokens),
            };
            // Each piece of a chunk cut for length gets the cues that lie in it.
            let (mut open, mut cues, last) = (styles, VecDeque::from(cues), units.len() - 1);
            for (index, unit) in units.iter_mut().enumerate() {
                let (low, high) = (unit.source.start - start, unit.source.end - start);
                let count = cues.partition_point(|cue| cue.at < high || index == last);
                unit.cues = cues.drain(..count).map(|cue| Cue { at: (cue.at - low).min(unit.text.len()), ..cue }).collect();
                let after = styles_after(&open, &unit.cues);
                unit.styles = std::mem::replace(&mut open, after);
            }
            self.prepared.extend(units);
        }
        self.pass_silent();
        Ok(())
    }

    /// Text without tokens renders nothing, so it is never handed to the model: once it is next
    /// in line it counts as delivered, and the stream moves on to its events or its end.
    pub fn pass_silent(&mut self) {
        let mut passed = false;
        while let Some(unit) = self.prepared.pop_front_if(|unit| unit.tokens.is_empty()) {
            self.committed = unit.source.end;
            passed = true;
        }
        if passed && !self.emit_events() && self.idle() {
            let _ = self.output.send(Delivery::End(self.finished));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Marks;
    use crate::models::{Cue, Mark, Styling};
    use crate::text::PreparedChunk;

    #[test]
    fn a_mark_goes_with_the_text_after_it_and_the_last_ones_with_the_last_text() {
        let whisper = vec![Styling { name: "whispering".into(), strength: None }];
        let mut marks = Marks::default();
        marks.pending.extend([
            Cue { at: 3, mark: Mark::Styles(whisper.clone()) },
            Cue { at: 7, mark: Mark::Action("laughter".into()) },
            Cue { at: 13, mark: Mark::Styles(Vec::new()) },
        ]);
        let chunk = |text: &str, start: usize, end: usize| PreparedChunk { text: text.into(), source: start..end, continues: false };
        assert_eq!(marks.take(&chunk("Ab cd.", 0, 7), 13), (Vec::new(), vec![Cue { at: 3, mark: Mark::Styles(whisper.clone()) }]));
        let inside = vec![Cue { at: 0, mark: Mark::Action("laughter".into()) }, Cue { at: 6, mark: Mark::Styles(Vec::new()) }];
        assert_eq!(marks.take(&chunk("Ef gh.", 7, 13), 13), (whisper, inside));
        assert!(marks.pending.is_empty() && marks.open.is_empty());
    }
}
