//! The start of a turn: what the engine sent since the last one, new takes into free slots,
//! the text rows this turn's first step takes along, and pages for the rows to come.

use super::align::Pointer;
use super::carry::Carry;
use super::native::{CODEBOOKS, FILL_BUCKETS, FillRow, PAGE, Slot, W8_TILE};
use super::serve::Serve;
use super::shared::{Chunk, Command, Request, Stage};
use super::take::{Heard, Take, Track, row_limit};
use super::voices::Found;
use crate::Result;

/// Text rows one step takes along at most.
pub(super) const FILL_ROWS: usize = FILL_BUCKETS[FILL_BUCKETS.len() - 1];

/// Rows a take may run ahead of the pages the host has given it: the step of this turn and
/// of the next, as the host sees a turn's counters one turn late, and two to spare.
pub(super) const AHEAD: usize = 4;
/// The text and audio tokens around a prompt's text.
pub(super) const FRAME: usize = 2;
/// Turns text rows wait for a tile of their own before they take one as they are.
const HELD_TURNS: usize = 2;

impl Serve {
    pub(super) fn receive(&mut self, commands: Vec<Command>) {
        for command in commands {
            match command {
                Command::Start(request) => self.waiting.push_back(*request),
                Command::Extend(request) => self.extensions.push_back(*request),
                Command::Close(stream) => {
                    self.carried.remove(&stream);
                    self.waiting.retain(|request| request.stream != stream);
                    self.extensions.retain(|request| request.stream != stream);
                    self.takes.iter_mut().filter(|take| take.stream == stream).for_each(|take| take.cancelled = true);
                }
                Command::Voice(name, path, adapter) => self.preloads.push_back((name, path, adapter)),
                Command::Forget(name) => self.voices.forget(&name),
                Command::ForgetAdapter(name) => self.adapters.forget(&name),
            }
        }
    }

    /// Gives waiting requests slots, oldest first, while the pool has pages for their text
    /// and one to spare for every track running. A request that continues its stream's unit
    /// before it waits for that one's audio and lets others pass.
    pub(super) fn admit(&mut self) -> Result<()> {
        self.preload()?;
        while let Some(request) = self.extensions.pop_front() {
            if !self.extend(&request)? {
                self.extensions.push_front(request);
                break;
            }
        }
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
            let (voice, adapter) = match self.find(position, room)? {
                Found::Ready(voice, adapter) => (voice, adapter),
                Found::Full => break,
                Found::Gone => {
                    let request = self.waiting.remove(position).expect("found above");
                    self.shared.deliver(request.stream, Chunk { unit: request.unit, audio: Vec::new(), alignment: None, stage: Stage::Ended });
                    continue;
                }
            };
            // Held from here, so making room cannot evict it.
            self.voices.hold(voice);
            while self.pool.free_pages() < room && self.voices.evict(&mut self.pool) {}
            if self.pool.free_pages() < room {
                self.voices.release(voice);
                break;
            }
            if let Some(adapter) = adapter {
                self.adapters.hold(adapter);
            }
            let request = self.waiting.remove(position).expect("found above");
            self.start(request, voice, adapter)?;
        }
        Ok(())
    }

    fn start(&mut self, request: Request, voice: usize, adapter: Option<usize>) -> Result<()> {
        let carry = self.carried.remove(&request.stream).filter(|carry| carry.continued_by(&request));
        let codes = carry.as_ref().map(Carry::codes).transpose()?.unwrap_or_default();
        let carried = carry.as_ref().map(|carry| carry.ids.as_slice());
        let shift = carried.map_or(0, |carried| self.frame.shift(carried.len()));
        let prompts = std::iter::once(&request.ids).chain(&request.plain).map(|ids| self.frame.prompt(carried, ids)).collect::<Vec<_>>();
        let cap = row_limit(request.ids.len() + FRAME, prompts[0].len() + codes.len());
        let slots = prompts.iter().map(|_| self.free_slots.pop_first().expect("free slots were counted")).collect::<Vec<_>>();
        let mut tracks = Vec::new();
        let mut sampling = Slot::default();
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
                open: i32::from(request.until.is_some() || request.timed),
                ..Slot::default()
            };
            self.state.write(&mut self.lm, *slot, state)?;
            sampling = state;
            tracks.push(Track { slot: *slot, tokens, codes: codes.clone(), own: 0, filled: 0, pages });
        }
        self.takes.push(Take {
            heard: Heard::new(),
            stream: request.stream,
            unit: request.unit,
            text: request.text,
            ids: request.ids,
            carry: request.params.carry,
            delivery: (request.voice, request.closes),
            alignment: request.alignment,
            adapter,
            words: request.words.iter().map(|(_, last)| *last).collect(),
            pointer: request.timed.then(|| Pointer::new(carry.as_ref().map_or(&[], |carry| &carry.words), carry.as_ref().map_or(0, |carry| carry.said), request.words, shift)),
            schedule: request.schedule.into(),
            until: request.until,
            held: request.timed,
            limit: cap,
            pause: None,
            resting: false,
            record: None,
            carried: carried.map(<[i32]>::to_vec),
            sampling,
            prompts: 1,
            prompt_rows: tracks.iter().map(Track::prompt).sum(),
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

    /// Text rows this turn's first step may take beside `slots` rows of codes. Rows past a
    /// whole tile of the weight products cost a step nearly as much as a full tile of them,
    /// so text that does not fit the tile the codes leave open waits, a few turns at most,
    /// until it fills most of a tile of its own.
    fn fill_limit(&mut self, slots: usize) -> usize {
        let wanted = |take: &Take| take.tracks.iter().map(|track| track.prompt() - track.filled).sum::<usize>();
        let wanted = self.takes.iter().filter(|take| take.ready.is_none() && !take.cancelled).map(wanted).sum::<usize>();
        let open = slots.next_multiple_of(W8_TILE) - slots;
        if wanted <= open || wanted - open >= W8_TILE / 2 || self.held == HELD_TURNS {
            self.held = 0;
            return FILL_ROWS;
        }
        self.held += 1;
        *FILL_BUCKETS.iter().rev().find(|bucket| **bucket <= open).expect("the buckets start at none")
    }

    /// The text rows of this turn's first step, padded to a row step: for each take still
    /// filling in, its tokens but the last of each track, then every track's last token in
    /// one step, so the tracks of a pair go live together. Returns them with the rows whose
    /// middle hidden state is a word's key (take, token, row) and the takes going live.
    pub(super) fn fill(&mut self, slots: usize) -> (Vec<FillRow>, Vec<(usize, usize, usize)>, Vec<usize>) {
        let limit = self.fill_limit(slots);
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
                while track.filled + 1 < track.prompt() && rows.len() < limit {
                    if twin == 0 && track.filled < track.tokens.len() {
                        keys.push((index, track.filled, rows.len()));
                    }
                    rows.push(row(track, None));
                    track.filled += 1;
                }
            }
            if take.tracks.iter().all(|track| track.filled + 1 == track.prompt()) && rows.len() + take.tracks.len() <= limit {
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

    /// Gives back the slots of takes whose stream closed, once no codec job holds them.
    pub(super) fn drop_cancelled(&mut self) -> Result<()> {
        while let Some(position) = self.takes.iter().position(|take| take.cancelled && !take.decoding) {
            self.free(position)?;
        }
        Ok(())
    }

    /// Takes back a take's slots and pages. Steps already queued still see its tables; what
    /// is queued from here on sees slots that are not live and write to the trash page.
    pub(super) fn free(&mut self, position: usize) -> Result<()> {
        let take = self.takes.remove(position);
        self.deferred.retain(|item| (item.stream, item.unit) != (take.stream, take.unit));
        // The takes after it moved down one; rows of the turn in flight name them by place.
        if let Some(previous) = &mut self.previous {
            previous.keys.retain(|(index, _, _)| *index != position);
            previous.keys.iter_mut().filter(|(index, _, _)| *index > position).for_each(|(index, _, _)| *index -= 1);
        }
        self.voices.release(take.voice);
        if let Some(adapter) = take.adapter {
            self.adapters.release(adapter);
        }
        for track in take.tracks {
            self.pool.list(&mut self.lm, track.slot, &[])?;
            self.state.write(&mut self.lm, track.slot, Slot::default())?;
            self.pool.give(track.pages);
            self.free_slots.insert(track.slot);
        }
        Ok(())
    }
}
