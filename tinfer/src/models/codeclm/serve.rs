//! The loop that generates: it owns the device and runs turn after turn. A turn queues decode
//! steps for every slot in use and only then looks at the counters the turn before left, so
//! the device never waits for the host: while it steps, the host sends the earlier frames
//! through the codec, on streams of their own, and hands finished audio to the engine.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use super::admit::FILL_ROWS;
use super::carry::Carry;
use super::lanes::{FIRST, Item, LATER, Lane};
use super::native::{Network, POINTER, PointerHead, Pool, ROW_STEP, RowInput, Slot, State, Steps, forward};
use super::shared::{Chunk, Request, Shared, Stage};
use super::take::{MAX_ROWS, Take};
use super::tokens::Frame;
use super::voices::{VOICE_ROWS, VOICE_TABLES, Voices};
use crate::Result;
use crate::gpu::{Context, Event, Gpu, Pinned};
use crate::trace::{Pulse, Spent};

/// Decode steps of a turn when no listener waits for a first chunk; one step when one does.
pub(super) const CHECK: usize = 4;
/// Later chunks go to the codec every so many turns, a few takes' at a time.
const LATER_TURNS: u64 = 4;
/// Samples a take's audio fades in and out over, so it starts and ends without a click.
const FADE_IN: usize = 720;
const FADE_OUT: usize = 360;

/// What a turn queued, for the next turn to read.
pub(super) struct Turn {
    index: u64,
    /// Marks the end of its steps and of the copy of the slots after them.
    event: Event,
    slots: usize,
    /// Each step's queries and keys for the word pointer, when a take reports timings.
    pointed: Vec<Pinned<f32>>,
    /// The first step's text rows that are words' keys: take, token, row.
    pub(super) keys: Vec<(usize, usize, usize)>,
}

pub(super) struct Serve {
    pub(super) network: Network,
    pub(super) lm: Gpu,
    pub(super) pool: Pool,
    pub(super) state: State,
    pub(super) steps: Steps,
    pub(super) voices: Voices,
    pub(super) waiting: VecDeque<Request>,
    /// Longer texts for takes that rest, waiting for pages.
    pub(super) extensions: VecDeque<Request>,
    /// Voices to run into the cache before the next requests.
    pub(super) preloads: VecDeque<(String, PathBuf)>,
    pub(super) takes: Vec<Take>,
    pub(super) free_slots: BTreeSet<usize>,
    /// The last unit each stream finished, for its next one to continue.
    pub(super) carried: HashMap<u64, Carry>,
    pub(super) frame: Frame,
    /// The word pointer head the captured steps run; none when the export has none.
    head: Option<PointerHead>,
    first: Lane,
    later: Lane,
    /// Later chunks due, waiting for the next batched codec call.
    pub(super) deferred: Vec<Item>,
    pub(super) shared: Arc<Shared>,
    index: u64,
    pub(super) previous: Option<Turn>,
    /// Where turns copy the slots, by turn parity: one is read while the next is written.
    snapshots: [Pinned<Slot>; 2],
    spare_pointed: Vec<Pinned<f32>>,
    /// Turns in a row that held text rows back for a fuller step.
    pub(super) held: usize,
    pulse: Pulse,
    spent: Spent,
}

impl Serve {
    /// A loop for `slots` slots on `context`, its arenas sized for the largest pass.
    pub fn new(context: Context, network: Network, head: Option<PointerHead>, frame: Frame, slots: usize, cache_bytes: usize, shared: Arc<Shared>) -> Result<Self> {
        let slots = slots.next_multiple_of(ROW_STEP);
        let pool = Pool::new(context, Pool::pages_in(cache_bytes), slots + VOICE_TABLES + 1)?;
        let state = State::new(context, slots, MAX_ROWS, FILL_ROWS)?;
        let mut lm = Gpu::urgent(context)?;
        let trash = pool.trash() as i32;
        let voice = RowInput { token: 0, codes: [0; 8], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0 };
        lm.reserve_for(|gpu| {
            state.pass(gpu, &network, head.as_ref(), &pool, slots, FILL_ROWS)?;
            forward(gpu, &network, &pool, &[voice; VOICE_ROWS], 0, false).map(drop)
        })?;
        pool.clear(&mut lm)?;
        state.clear(&mut lm)?;
        lm.synchronize()?;
        let steps = Steps::capture(&mut lm, &state, &network, head.as_ref(), &pool, slots)?;
        Ok(Self {
            first: Lane::new(context, &network, &state, true, FIRST)?,
            later: Lane::new(context, &network, &state, false, LATER)?,
            snapshots: [Pinned::new(context, slots)?, Pinned::new(context, slots)?],
            voices: Voices::new(slots),
            free_slots: (0..slots).collect(),
            carried: HashMap::new(),
            frame,
            network,
            lm,
            pool,
            state,
            steps,
            waiting: VecDeque::new(),
            extensions: VecDeque::new(),
            preloads: VecDeque::new(),
            takes: Vec::new(),
            head,
            deferred: Vec::new(),
            shared,
            index: 0,
            previous: None,
            spare_pointed: Vec::new(),
            held: 0,
            pulse: Pulse::new("codeclm"),
            spent: Spent::default(),
        })
    }

    /// Runs turns until the engine drops the model.
    pub fn run(mut self) {
        let context = self.lm.context;
        let served = context.bind().and_then(|()| {
            let mut idle = true;
            while let Some(commands) = self.shared.commands(idle) {
                self.receive(commands);
                let started = Instant::now();
                idle = !self.turn()?;
                if !idle {
                    self.pulse.turn(started.elapsed(), self.takes.len(), self.waiting.len(), std::mem::take(&mut self.spent));
                }
            }
            Ok(())
        });
        if let Err(error) = served {
            self.shared.fail(&error);
        }
    }

    /// One turn; false when it found nothing to do.
    fn turn(&mut self) -> Result<bool> {
        let started = Instant::now();
        self.drop_cancelled()?;
        self.admit()?;
        let last_slot = self.takes.iter().flat_map(|take| &take.tracks).map(|track| track.slot + 1).max();
        let slots = last_slot.map_or(0, |last| last.next_multiple_of(ROW_STEP));
        let (rows, keys, going_live) = self.fill(slots);
        self.grow()?;
        let generating = self.takes.iter().any(|take| take.ready.is_some() && !take.sealed && !take.cancelled && !take.resting);
        let mut queued = None;
        if generating || !rows.is_empty() {
            // A take whose text grew has a listener waiting too: its audio stopped where it paused.
            let urgent = !self.waiting.is_empty() || self.takes.iter().any(|take| !take.resting && (take.emitted == 0 || take.ready.is_none()));
            let count = if urgent { 1 } else { CHECK };
            let timed = self.head.is_some() && self.takes.iter().any(|take| take.pointer.is_some());
            let mut pointed = Vec::new();
            for step in 0..count {
                let fill = if step == 0 { rows.as_slice() } else { &[] };
                if timed {
                    let spare = match self.spare_pointed.pop() {
                        Some(spare) => spare,
                        None => Pinned::new(self.lm.context, (self.state.capacity + FILL_ROWS) * POINTER)?,
                    };
                    pointed.push(spare);
                }
                self.steps.run(&mut self.lm, &self.state, slots, fill, pointed.last_mut())?;
            }
            for index in going_live {
                let take = &mut self.takes[index];
                take.ready = Some(self.index);
                for track in &take.tracks {
                    self.state.set_live(&mut self.lm, track.slot, true)?;
                }
            }
            self.state.read_later(&mut self.lm, &mut self.snapshots[(self.index % 2) as usize], slots)?;
            queued = Some(Turn { index: self.index, event: self.lm.mark_event()?, slots, pointed, keys });
            self.index += 1;
        }
        self.spent.queue += started.elapsed();
        if let Some(previous) = std::mem::replace(&mut self.previous, queued) {
            self.look(previous)?;
        }
        // With nothing queued the loop would spin on the codec's events; it waits for them.
        let resting = self.previous.is_none();
        self.hand_over(resting, resting)?;
        let working = self.takes.iter().any(|take| !take.resting) || !self.waiting.is_empty() || !self.extensions.is_empty();
        Ok(working || self.previous.is_some() || self.first.busy() || self.later.busy())
    }

    /// Reads what `turn` left: how far each take is, where it is in its words, and which
    /// takes have a chunk for the codec. First chunks are decoded and handed over at once.
    fn look(&mut self, turn: Turn) -> Result<()> {
        let started = Instant::now();
        turn.event.wait()?;
        self.spent.steps += started.elapsed();
        let snapshot = self.snapshots[(turn.index % 2) as usize].values()[..turn.slots].to_vec();
        if !turn.pointed.is_empty() {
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
                if take.pause.is_some() {
                    for track in &take.tracks {
                        self.state.set_live(&mut self.lm, track.slot, false)?;
                    }
                }
                let said = pointer.said();
                while let Some((_, guidance)) = take.schedule.pop_front_if(|(words, _)| *words <= said) {
                    self.state.set_guidance(&mut self.lm, slot, guidance)?;
                }
            }
        }
        self.spare_pointed.extend(turn.pointed);
        let (mut firsts, mut rested) = (Vec::new(), Vec::new());
        for (position, take) in self.takes.iter_mut().enumerate().filter(|(_, take)| take.ready.is_some_and(|ready| ready <= turn.index)) {
            let slot = snapshot[take.slot()];
            (take.rows, take.ended) = take.pause.map_or((slot.count as usize, slot.live == 0), |rows| (rows, false));
            if take.decoding || take.cancelled || take.resting {
                continue;
            }
            let limit = if take.emitted == 0 { FIRST.frames } else { LATER.frames };
            let Some(window) = take.window(limit) else {
                rested.extend(take.pause.map(|_| position));
                continue;
            };
            take.decoding = true;
            take.sealed = window.last;
            let item = Item { stream: take.stream, unit: take.unit, slot: take.slot(), window };
            if take.emitted == 0 { firsts.push(item) } else { self.deferred.push(item) }
        }
        for position in rested {
            self.rest(position)?;
        }
        if !firsts.is_empty() {
            let started = Instant::now();
            self.first.launch(&self.network, &self.state, &turn.event, firsts)?;
            self.hand_over(true, false)?;
            self.spent.first_audio += started.elapsed();
        }
        // With no turn queued after this one, nothing later would send them; and a take's
        // last chunk goes at once, since its slot is taken until that chunk has left.
        let pressing = self.previous.is_none() || self.deferred.iter().any(|item| item.window.last);
        if !self.deferred.is_empty() && (turn.index % LATER_TURNS == 0 || pressing) {
            self.later.launch(&self.network, &self.state, &turn.event, std::mem::take(&mut self.deferred))?;
        }
        Ok(())
    }

    /// Gives the engine the chunks the codec finished, waiting for a lane's jobs when told
    /// to, and frees the slots of takes whose last chunk left.
    fn hand_over(&mut self, wait_first: bool, wait_later: bool) -> Result<()> {
        let mut done = self.first.finished(wait_first)?;
        done.extend(self.later.finished(wait_later)?);
        for (item, mut audio) in done {
            let position = self.takes.iter().position(|take| (take.stream, take.unit) == (item.stream, item.unit)).expect("a decoding take stays");
            let take = &mut self.takes[position];
            take.decoding = false;
            if take.cancelled {
                continue;
            }
            if item.window.sent.start == 0 {
                audio.iter_mut().take(FADE_IN).enumerate().for_each(|(index, sample)| *sample *= index as f32 / FADE_IN as f32);
            }
            if item.window.last {
                audio.iter_mut().rev().take(FADE_OUT).enumerate().for_each(|(index, sample)| *sample *= index as f32 / FADE_OUT as f32);
            }
            let alignment = take.pointer.as_ref().and_then(|pointer| pointer.alignment(take.alignment, &take.text, &item.window.sent, item.window.last));
            take.emitted = item.window.sent.end;
            let stage = if item.window.last { Stage::Ended } else { Stage::Running };
            self.shared.deliver(take.stream, Chunk { unit: take.unit, audio, alignment, stage });
            if item.window.last {
                self.keep(position)?;
                self.free(position)?;
            }
        }
        Ok(())
    }
}
