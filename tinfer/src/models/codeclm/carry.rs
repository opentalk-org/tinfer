//! What a stream's next sentence continues from: the text and the audio of the sentence
//! before it. Its prompt then reads as one text whose first sentence is already said, so the
//! voice goes on as it was instead of starting again from the reference.
//!
//! A text still arriving is said the same way. Its take stops once the words it was to say
//! are said, and goes on in its slots when the text has grown: the longer text, then the rows
//! generated so far, run again as its prompt.

use std::collections::VecDeque;

use super::admit::{AHEAD, FRAME};
use super::native::{BEGIN_CODE, CODEBOOKS, PAGE, Slot, TABLE_PAGES};
use super::serve::Serve;
use super::shared::{Chunk, Request, Stage};
use super::take::{MAX_ROWS, row_limit};
use crate::Result;
use crate::gpu::{Event, Pinned};
use crate::trace::stamp;

/// The most rows of audio a unit carries, thirty seconds: about what the longest sentence the
/// engine sends makes. After a longer unit the next starts from the reference, so its prompt
/// leaves its table room for its own audio.
pub(super) const CARRY_ROWS: usize = 750;

pub(super) struct Carry {
    /// The unit's voice and the styles open where it ended.
    delivery: (String, Vec<String>),
    /// The unit's text.
    pub ids: Vec<i32>,
    /// The last token of each of its words, for the next unit's word pointer.
    pub words: Vec<usize>,
    rows: Pinned<i32>,
    /// Rows of `rows` that are the unit's audio.
    pub count: usize,
    /// Marks the end of the copy of `rows` from the device.
    copied: Event,
}

impl Carry {
    /// Whether `request` goes on as the unit ended: in its voice, with the same styles open.
    /// After a style closes or the voice changes, audio said the old way would pull the new
    /// unit back into it, so that unit starts from the reference.
    pub fn continued_by(&self, request: &Request) -> bool {
        request.params.carry && self.delivery.0 == request.voice && self.delivery.1 == request.opens
    }

    /// The unit's rows under the delay pattern, up to where its first codebook ended. A unit
    /// that itself continued one has, where a stream's first rows hold the begin code, the
    /// end of the audio before it; that is no part of this unit, so the begin code goes back.
    pub fn codes(&self) -> Result<Vec<[i32; CODEBOOKS]>> {
        self.copied.wait()?;
        let rows = self.rows.values()[..self.count * CODEBOOKS].chunks_exact(CODEBOOKS).enumerate();
        Ok(rows.map(|(row, codes)| std::array::from_fn(|codebook| if codebook > row { BEGIN_CODE } else { codes[codebook] })).collect())
    }
}

impl Serve {
    /// Whether `request` continues a unit that is still being generated.
    pub(super) fn follows(&self, request: &Request) -> bool {
        request.params.carry && self.takes.iter().any(|take| take.stream == request.stream)
    }

    /// The prompt rows `request` gets before its own text: what its stream carries, when
    /// it asks to continue.
    pub(super) fn carried_rows(&self, request: &Request) -> usize {
        let carry = self.carried.get(&request.stream).filter(|carry| carry.continued_by(request));
        carry.map_or(0, |carry| self.frame.shift(carry.ids.len()) + carry.count)
    }

    /// Keeps the take at `position`, whose last chunk is leaving, for its stream's next
    /// unit: its text, and a copy of its rows queued behind the steps that recorded them.
    pub(super) fn keep(&mut self, position: usize) -> Result<()> {
        let take = &self.takes[position];
        eprintln!("{} take model=codeclm stream={} prompts={} prompt_rows={} rows={}", stamp(), take.stream, take.prompts, take.prompt_rows, take.rows);
        // The rows after the first codebook's end code only close the other codebooks.
        let count = take.rows.saturating_sub(CODEBOOKS - 1);
        self.carried.remove(&take.stream);
        if !take.carry || count == 0 || count > CARRY_ROWS {
            return Ok(());
        }
        let mut rows = Pinned::new(self.lm.context, CARRY_ROWS * CODEBOOKS)?;
        self.state.read_rows_later(&mut self.lm, take.slot(), &mut rows, count)?;
        let carry = Carry { delivery: take.delivery.clone(), ids: take.ids.clone(), words: take.words.clone(), rows, count, copied: self.lm.mark_event()? };
        self.carried.insert(take.stream, carry);
        Ok(())
    }

    /// Lets the paused take at `position` rest: its rows are copied for the prompt of its
    /// longer text, and its stream is told that it waits for one.
    pub(super) fn rest(&mut self, position: usize) -> Result<()> {
        let take = &mut self.takes[position];
        let rows = take.pause.expect("a take rests after it paused");
        let mut record = match take.record.take() {
            Some((record, _)) => record,
            None => Pinned::new(self.lm.context, MAX_ROWS * CODEBOOKS)?,
        };
        self.state.read_rows_later(&mut self.lm, take.slot(), &mut record, rows)?;
        take.record = Some((record, self.lm.mark_event()?));
        take.resting = true;
        self.shared.deliver(take.stream, Chunk { unit: take.unit, audio: Vec::new(), alignment: None, stage: Stage::Paused });
        Ok(())
    }

    /// Gives the resting take of `request`'s stream its longer text: the text and the rows it
    /// has are its prompt again, and it generates on from its next row. False when the pool
    /// has no pages for the longer prompt now.
    pub(super) fn extend(&mut self, request: &Request) -> Result<bool> {
        let position = self.takes.iter().position(|take| take.stream == request.stream && take.resting).expect("a longer text is for a resting take");
        let take = &mut self.takes[position];
        let rows = take.pause.expect("a resting take paused");
        // A take keeps the slots it started with: tags that came later are said unguided.
        let texts = [&request.ids, request.plain.as_ref().unwrap_or(&request.ids)];
        let prompts = texts.iter().take(take.tracks.len()).map(|ids| self.frame.prompt(take.carried.as_deref(), ids)).collect::<Vec<_>>();
        let pages = |tokens: usize, carried: usize| (tokens + carried + rows + AHEAD).div_ceil(PAGE).min(TABLE_PAGES);
        let wanted = prompts.iter().zip(&take.tracks).map(|(tokens, track)| pages(tokens.len(), track.codes.len() - track.own).saturating_sub(track.pages.len()));
        let wanted = wanted.sum::<usize>();
        while self.pool.free_pages() < wanted && self.voices.evict(&mut self.pool) {}
        if self.pool.free_pages() < wanted {
            return Ok(false);
        }
        let (record, copied) = take.record.as_ref().expect("a resting take has its rows copied");
        copied.wait()?;
        let own = record.values()[..rows * CODEBOOKS].chunks_exact(CODEBOOKS).map(|codes| std::array::from_fn(|codebook| codes[codebook]));
        let own = own.collect::<Vec<[i32; CODEBOOKS]>>();
        let said = take.pointer.as_ref().expect("a take that pauses follows its words").said();
        let mut schedule = VecDeque::from(request.schedule.clone());
        let mut guidance = request.params.tag_guidance;
        while let Some((_, later)) = schedule.pop_front_if(|(words, _)| *words <= said) {
            guidance = later;
        }
        for (track, tokens) in take.tracks.iter_mut().zip(prompts) {
            let carried = track.codes.len() - track.own;
            let more = pages(tokens.len(), carried).saturating_sub(track.pages.len());
            track.pages.extend(self.pool.take(more).expect("free pages were counted"));
            self.pool.list(&mut self.lm, track.slot, &track.pages)?;
            track.codes.truncate(carried);
            track.codes.extend(&own);
            (track.tokens, track.own, track.filled) = (tokens, rows, 0);
            let state = Slot {
                live: 0,
                // A take that carries audio is past its first rows from its start.
                delay: (if carried > 0 { CODEBOOKS } else { rows.min(CODEBOOKS) }) as i32,
                countdown: -1,
                count: rows as i32,
                fill: track.prompt() as i32,
                cap: row_limit(request.ids.len() + FRAME, track.tokens.len() + carried) as i32,
                guidance,
                open: i32::from(request.until.is_some()),
                ..take.sampling
            };
            self.state.write(&mut self.lm, track.slot, state)?;
        }
        let shift = take.carried.as_ref().map_or(0, |carried| self.frame.shift(carried.len()));
        take.words = request.words.iter().map(|(_, last)| *last).collect();
        take.pointer.as_mut().expect("checked above").extend(request.words.clone(), shift, rows);
        (take.text, take.ids, take.delivery.1) = (request.text.clone(), request.ids.clone(), request.closes.clone());
        (take.schedule, take.until, take.pause, take.resting, take.ready) = (schedule, request.until, None, false, None);
        take.prompts += 1;
        take.prompt_rows += take.tracks.iter().map(|track| track.prompt()).sum::<usize>();
        Ok(true)
    }
}
