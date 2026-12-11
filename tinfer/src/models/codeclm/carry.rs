//! What a stream's next sentence continues from: the text and the audio of the sentence
//! before it. Its prompt then reads as one text whose first sentence is already said, so the
//! voice goes on as it was instead of starting again from the reference.
//!
//! A text still arriving is said the same way. Its take stops once the words it was to say
//! are said, and goes on in its slots when the text has grown: the longer text, then the rows
//! generated so far, run again as its prompt.

use std::collections::VecDeque;
use std::mem::offset_of;

use super::admit::{AHEAD, FRAME};
use super::align::Pointer;
use super::native::{BEGIN_CODE, CODEBOOKS, PAGE, POINTER, Slot, TABLE_PAGES};
use super::serve::{Serve, Turn};
use super::shared::{Chunk, Request, Stage};
use super::take::{MAX_ROWS, row_limit};
use crate::Result;
use crate::gpu::{Event, Pinned};
use crate::log::of;
use crate::metrics::METRICS;
use crate::trace::rounded;

/// The most rows of audio a unit carries, thirty seconds: about what the longest sentence the
/// engine sends makes. After a longer unit the next starts from the reference, so its prompt
/// leaves its table room for its own audio.
pub(super) const CARRY_ROWS: usize = 750;

/// Rows a pointer may stand on one word before its take may end all the same, three seconds:
/// longer than a word takes, a date written in digits among them. A take kept from ending
/// after the model was done says sounds its pointer cannot follow, so the pointer would
/// never reach the last word and the take would run to its row limit.
const STUCK: usize = 75;

/// Rows a take goes on after its last word before it may end, an eighth of a second. Told to
/// speak fast the model ends the moment it may, and with no row after the word its last
/// sound is cut off.
const TAIL: usize = 3;

/// Rows a take may still record once its pointer moved on a word: a second, and `TOKEN_ROWS`
/// for each text token from that word on. A take whose pointer stands for longer says its
/// text again or sounds that are not its text, and would go on to its row limit. Of nine
/// thousand words of call texts spoken at 140% of the voice's pace, the slowest take needed 23
/// rows and 10 a token.
const SPARE_ROWS: usize = 25;
const TOKEN_ROWS: usize = 14;

pub(super) struct Carry {
    /// The unit's voice and the styles open where it ended.
    delivery: (String, Vec<String>),
    /// The unit's text.
    pub ids: Vec<i32>,
    /// The last token of each of its words, for the next unit's word pointer.
    pub words: Vec<usize>,
    /// How many of its words its pointer heard said: all of them, unless the model ended the
    /// unit before its text did.
    pub said: usize,
    rows: Pinned<i32>,
    /// Rows of `rows` that are the unit's audio.
    pub count: usize,
    /// Marks the end of the copy of `rows` from the device.
    copied: Event,
}

impl Carry {
    /// Whether `request` goes on from the unit: in its voice. A change of styles does not
    /// part them: a text that changes its styles sentence by sentence would else be said as
    /// so many separate recordings, and the tags of the new unit steer it out of the old way.
    pub fn continued_by(&self, request: &Request) -> bool {
        request.params.carry && self.delivery.0 == request.voice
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
        let suspects = take.suspects();
        METRICS.takes.inc();
        for flag in &suspects {
            METRICS.suspect_takes.with_label_values(&[flag]).inc();
        }
        of(take.stream).in_scope(|| {
            tracing::info!(
                tts.take.unit = take.unit,
                tts.take.text = take.text,
                tts.take.seed = take.sampling.seed,
                tts.take.temperature = rounded(f64::from(take.sampling.temperature), 3),
                tts.take.top_k = take.sampling.top_k,
                tts.take.tag_guidance = rounded(f64::from(take.sampling.guidance), 3),
                tts.take.guided = take.tracks.len() > 1,
                tts.take.carried = take.carried.is_some(),
                tts.take.prompts = take.prompts,
                tts.take.prompt_rows = take.prompt_rows,
                tts.take.rows = take.rows,
                tts.take.row_limit = take.sampling.cap,
                tts.take.words = take.words.len(),
                tts.take.words_said = take.pointer.as_ref().map(Pointer::said),
                tts.take.first_audio_ms = take.heard.first_audio.map(|at| at.duration_since(take.heard.started).as_millis() as u64),
                tts.take.total_ms = take.heard.started.elapsed().as_millis() as u64,
                tts.take.cache_wait_ms = take.heard.wait.total.as_millis() as u64,
                tts.take.suspect = suspects.join(","),
                "Take finished"
            );
            if !suspects.is_empty() {
                tracing::warn!(tts.take.unit = take.unit, tts.take.suspect = suspects.join(","), "Take suspect");
            }
        });
        // The rows after the first codebook's end code only close the other codebooks.
        let count = take.rows.saturating_sub(CODEBOOKS - 1);
        self.carried.remove(&take.stream);
        if !take.carry || count == 0 || count > CARRY_ROWS {
            return Ok(());
        }
        let mut rows = Pinned::new(self.lm.context, CARRY_ROWS * CODEBOOKS)?;
        self.state.read_rows_later(&mut self.lm, take.slot(), &mut rows, count)?;
        let said = take.pointer.as_ref().map_or(take.words.len(), Pointer::said);
        let carry = Carry { delivery: take.delivery.clone(), ids: take.ids.clone(), words: take.words.clone(), said, rows, count, copied: self.lm.mark_event()? };
        self.carried.insert(take.stream, carry);
        Ok(())
    }

    /// Moves the takes' pointers on by the rows `turn` recorded, as `snapshot` counts them,
    /// and acts on where they are: a take pauses once the words it was to say are said, its
    /// steering changes where a style opens or closes, and it may end once its last word is
    /// said.
    pub(super) fn follow(&mut self, turn: &Turn, snapshot: &[Slot]) -> Result<()> {
        let pointed = |step: usize, row: usize| &turn.pointed[step].values()[row * POINTER..][..POINTER];
        for (take, token, row) in &turn.keys {
            if let Some(pointer) = &mut self.takes[*take].pointer {
                pointer.key(*token, pointed(0, turn.slots + row));
            }
        }
        for take in self.takes.iter_mut().filter(|take| take.pause.is_none() && take.ready.is_some_and(|ready| ready <= turn.index)) {
            let (slot, before, after) = (take.slot(), take.rows, snapshot[take.slot()].count as usize);
            let Some(pointer) = &mut take.pointer else { continue };
            // A live slot records a row every step of a turn, from its first. The rows
            // after the one that said the last word to say are dropped.
            for step in 0..after - before {
                pointer.advance(pointed(step, slot));
                if take.until.is_some_and(|until| pointer.said() >= until) {
                    take.pause = Some(before + step + 1);
                    break;
                }
            }
            // How long the pointer stands counts from the take's last text on: a longer text
            // gives it as long again to find its words.
            let stood = pointer.stood().min(after - take.tracks[0].own);
            // A take that is to pause but whose pointer is lost will not reach its pause: it
            // would say sounds that are not its text up to its row limit. It pauses where it is.
            if take.pause.is_none() && take.until.is_some() && stood >= STUCK {
                take.pause = Some(after);
                take.heard.lost = true;
            }
            if take.pause.is_some() {
                // A take held for a page stops waiting for it here: its longer text brings its own.
                take.heard.wait.total += take.heard.wait.since.take().map(|since| since.elapsed()).unwrap_or_default();
                for track in &take.tracks {
                    self.state.switch(&mut self.lm, track.slot, offset_of!(Slot, live), false)?;
                }
            }
            // The model ends some takes with their last words unsaid or cut, most often when
            // it is steered to speak fast or continues a unit in a voice whose reference breaks
            // off. So the end code comes into reach only a little after the last word is said,
            // or once the pointer is lost; while more text is to come the take pauses before that instead.
            let free = take.held && take.until.is_none() && (pointer.left() == 0 && stood > TAIL || stood >= STUCK);
            take.heard.lost |= free && pointer.left() != 0;
            take.held &= !free;
            for track in take.tracks.iter().filter(|_| free) {
                self.state.switch(&mut self.lm, track.slot, offset_of!(Slot, open), false)?;
            }
            let stop = (after - stood + SPARE_ROWS + TOKEN_ROWS * pointer.ahead()).min(take.limit);
            if take.until.is_none() && stop != take.sampling.cap as usize {
                take.sampling.cap = stop as i32;
                for track in &take.tracks {
                    self.state.set_cap(&mut self.lm, track.slot, stop)?;
                }
            }
            let said = pointer.said();
            // Both slots of a pair draw the same code only while they are steered alike.
            while let Some((_, guidance)) = take.schedule.pop_front_if(|(words, _)| *words <= said) {
                for track in &take.tracks {
                    self.state.set_guidance(&mut self.lm, track.slot, guidance)?;
                }
            }
        }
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
        // The tagged prompt is the longest, so its limit holds for the plain one as well.
        take.limit = row_limit(request.ids.len() + FRAME, prompts[0].len() + take.tracks[0].codes.len() - take.tracks[0].own);
        take.sampling.cap = take.limit as i32;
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
                cap: take.limit as i32,
                guidance,
                open: 1,
                ..take.sampling
            };
            self.state.write(&mut self.lm, track.slot, state)?;
        }
        let shift = take.carried.as_ref().map_or(0, |carried| self.frame.shift(carried.len()));
        take.words = request.words.iter().map(|(_, last)| *last).collect();
        take.pointer.as_mut().expect("checked above").extend(request.words.clone(), shift, rows);
        (take.text, take.ids, take.delivery.1) = (request.text.clone(), request.ids.clone(), request.closes.clone());
        (take.schedule, take.until, take.pause, take.resting, take.ready, take.held) = (schedule, request.until, None, false, None, true);
        take.prompts += 1;
        take.prompt_rows += take.tracks.iter().map(|track| track.prompt()).sum::<usize>();
        Ok(true)
    }
}
