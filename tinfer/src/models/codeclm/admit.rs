//! The start of a turn: what the engine sent since the last one, new takes into free slots,
//! the text rows this turn's first step takes along, and pages for the rows to come.

use super::align::Pointer;
use super::carry::Carry;
use super::native::{CODEBOOKS, FILL_BUCKETS, FillRow, PAGE, Slot};
use super::serve::{CHECK, Serve};
use super::shared::{Command, Request};
use super::take::{Take, Track, row_limit};
use crate::Result;

/// Text rows one step takes along at most.
pub(super) const FILL_ROWS: usize = FILL_BUCKETS[FILL_BUCKETS.len() - 1];

/// Rows a take may run ahead of the pages the host has given it: the steps of this turn and
/// the next, as the host sees a turn's counters one turn late.
const AHEAD: usize = 2 * CHECK + 2;
/// The text and audio tokens around a prompt's text.
const FRAME: usize = 2;

impl Serve {
    pub(super) fn receive(&mut self, commands: Vec<Command>) {
        for command in commands {
            match command {
                Command::Start(request) => self.waiting.push_back(*request),
                Command::Close(stream) => {
                    self.carried.remove(&stream);
                    self.waiting.retain(|request| request.stream != stream);
                    self.takes.iter_mut().filter(|take| take.stream == stream).for_each(|take| take.cancelled = true);
                }
            }
        }
    }

    /// Gives waiting requests slots, oldest first, while the pool has pages for their text
    /// and one to spare for every track running. A request that continues its stream's unit
    /// before it waits for that one's audio and lets others pass.
    pub(super) fn admit(&mut self) -> Result<()> {
        while let Some(position) = self.waiting.iter().position(|request| !self.follows(request)) {
            let request = &self.waiting[position];
            let prompts = std::iter::once(&request.ids).chain(&request.plain);
            let carried = self.carried_rows(request);
            let needed = prompts.clone().map(|ids| (ids.len() + FRAME + carried + AHEAD).div_ceil(PAGE)).sum::<usize>();
            let running = self.takes.iter().map(|take| take.tracks.len()).sum::<usize>();
            if self.free_slots.len() < prompts.count() {
                break;
            }
            let room = needed + running;
            let Some(voice) = self.voices.get(&mut self.lm, &self.network, &mut self.pool, &request.voice, &request.voice_path, room)? else { break };
            // Held from here, so making room cannot evict it.
            self.voices.hold(voice);
            while self.pool.free_pages() < room && self.voices.evict(&mut self.pool) {}
            if self.pool.free_pages() < room {
                self.voices.release(voice);
                break;
            }
            let request = self.waiting.remove(position).expect("found above");
            self.start(request, voice)?;
        }
        Ok(())
    }

    fn start(&mut self, request: Request, voice: usize) -> Result<()> {
        let carry = self.carried.remove(&request.stream).filter(|carry| carry.continued_by(&request));
        let codes = carry.as_ref().map(Carry::codes).transpose()?.unwrap_or_default();
        let carried = carry.as_ref().map(|carry| carry.ids.as_slice());
        let shift = carried.map_or(0, |carried| self.frame.shift(carried.len()));
        let prompts = std::iter::once(&request.ids).chain(&request.plain).map(|ids| self.frame.prompt(carried, ids)).collect::<Vec<_>>();
        let cap = row_limit(request.ids.len() + FRAME, prompts[0].len() + codes.len());
        let slots = prompts.iter().map(|_| self.free_slots.pop_first().expect("free slots were counted")).collect::<Vec<_>>();
        let mut tracks = Vec::new();
        for (tokens, slot) in prompts.into_iter().zip(&slots) {
            let prompt = tokens.len() + codes.len();
            let pages = self.pool.take((prompt + AHEAD).div_ceil(PAGE)).expect("free pages were counted");
            self.pool.list(&mut self.lm, *slot, &pages)?;
            let state = Slot {
                countdown: -1,
                // Carried audio is past its first rows, where codebooks start one by one.
                delay: if codes.is_empty() { 0 } else { CODEBOOKS as i32 },
                fill: prompt as i32,
                cap: cap as i32,
                voice_table: self.voices.table(voice) as i32,
                prefix_length: self.voices.length(voice) as i32,
                tagged: slots[0] as i32,
                plain: slots.get(1).map_or(-1, |slot| *slot as i32),
                top_k: request.params.top_k as i32,
                guidance: request.params.tag_guidance,
                temperature: request.params.temperature,
                seed: request.seed,
                ..Slot::default()
            };
            self.state.write(&mut self.lm, *slot, state)?;
            tracks.push(Track { slot: *slot, tokens, codes: codes.clone(), filled: 0, pages });
        }
        self.takes.push(Take {
            stream: request.stream,
            unit: request.unit,
            text: request.text,
            ids: request.ids,
            shift,
            carry: request.params.carry,
            delivery: (request.voice, request.closes),
            alignment: request.alignment,
            pointer: request.words.map(Pointer::new),
            schedule: request.schedule.into(),
            voice,
            tracks,
            ready: None,
            rows: 0,
            ended: false,
            sealed: false,
            emitted: 0,
            decoding: false,
            cancelled: false,
        });
        Ok(())
    }

    /// The text rows of this turn's first step, padded to a row step: for each take still
    /// filling in, its tokens but the last of each track, then every track's last token in
    /// one step, so the tracks of a pair go live together. Returns them with the rows whose
    /// middle hidden state is a word's key (take, token, row) and the takes going live.
    pub(super) fn fill(&mut self) -> (Vec<FillRow>, Vec<(usize, usize, usize)>, Vec<usize>) {
        let (mut rows, mut keys, mut live) = (Vec::new(), Vec::new(), Vec::new());
        for (index, take) in self.takes.iter_mut().enumerate().filter(|(_, take)| take.ready.is_none() && !take.cancelled) {
            let (table, length) = (self.voices.table(take.voice) as i32, self.voices.length(take.voice) as i32);
            let row = |track: &Track, target| FillRow {
                token: track.tokens.get(track.filled).copied().unwrap_or(-1),
                codes: track.filled.checked_sub(track.tokens.len()).map_or([0; CODEBOOKS], |row| track.codes[row]),
                prefix_table: table,
                prefix_length: length,
                own_table: track.slot as i32,
                position: track.filled as i32,
                target,
            };
            for (twin, track) in take.tracks.iter_mut().enumerate() {
                while track.filled + 1 < track.prompt() && rows.len() < FILL_ROWS {
                    // A word's key is counted from the text token; a carried text lies between.
                    let own = track.filled == 0 || track.filled > take.shift;
                    if twin == 0 && own && track.filled < track.tokens.len() {
                        keys.push((index, track.filled.saturating_sub(take.shift), rows.len()));
                    }
                    rows.push(row(track, None));
                    track.filled += 1;
                }
            }
            if take.tracks.iter().all(|track| track.filled + 1 == track.prompt()) && rows.len() + take.tracks.len() <= FILL_ROWS {
                for track in &mut take.tracks {
                    rows.push(row(track, Some(track.slot)));
                    track.filled += 1;
                }
                live.push(index);
            }
        }
        let trash = self.pool.trash() as i32;
        let pad = FillRow { token: 0, codes: [0; CODEBOOKS], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0, target: None };
        let bucket = *FILL_BUCKETS.iter().find(|bucket| **bucket >= rows.len()).expect("a step's text rows fit the largest bucket");
        rows.resize(bucket, pad);
        (rows, keys, live)
    }

    /// Pages under the rows each generating take may record before the host looks again.
    /// A take the pool has no page for stops where it is: its audio ends early.
    pub(super) fn grow(&mut self) -> Result<()> {
        for take in self.takes.iter_mut().filter(|take| take.ready.is_some() && !take.ended && !take.cancelled) {
            for track in &mut take.tracks {
                let wanted = track.pages_for(take.rows + AHEAD);
                if wanted <= track.pages.len() {
                    continue;
                }
                while self.pool.free_pages() < wanted - track.pages.len() && self.voices.evict(&mut self.pool) {}
                match self.pool.take(wanted - track.pages.len()) {
                    Some(pages) => {
                        track.pages.extend(pages);
                        self.pool.list(&mut self.lm, track.slot, &track.pages)?;
                    }
                    None => self.state.set_live(&mut self.lm, track.slot, false)?,
                }
            }
        }
        Ok(())
    }
}
