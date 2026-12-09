//! The server's log on stderr: a line for every stream when it closes, saying how long its
//! audio took from the server's side, and a line every few seconds for a busy model loop.
//! A line is `name=value` pairs after the time.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{SendError, Sender};

use crate::engine::Delivery;

/// The time of day in UTC, to the millisecond, that starts a log line.
pub(crate) fn stamp() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).expect("the clock is past 1970");
    let seconds = now.as_secs() % 86_400;
    format!("{:02}:{:02}:{:02}.{:03}", seconds / 3600, seconds / 60 % 60, seconds % 60, now.subsec_millis())
}

fn millis(from: Instant, to: Option<Instant>) -> String {
    to.map_or("-".to_owned(), |to| to.duration_since(from).as_millis().to_string())
}

/// A stream's way out of the engine. It measures what passes and logs it when the stream is
/// dropped, so every stream is logged however it stops.
pub(crate) struct Outlet {
    tx: Sender<Delivery>,
    id: u64,
    model: String,
    voice: String,
    sample_rate: u32,
    /// Streams the model served when this one opened, itself among them.
    streams: usize,
    created: Instant,
    /// Bytes of text given, and when the first came: latencies count from there.
    chars: usize,
    heard: Option<Instant>,
    first_audio: Option<Instant>,
    /// When a listener who plays the audio as it comes runs out of it.
    dry: Option<Instant>,
    /// How long that listener waited for audio after the first.
    stalled: Duration,
    chunks: usize,
    audio: Duration,
    ended: Option<(Instant, String)>,
}

impl Outlet {
    pub fn new(tx: Sender<Delivery>, id: u64, model: &str, voice: &str, sample_rate: u32, streams: usize) -> Self {
        Self {
            tx,
            id,
            model: model.to_owned(),
            voice: voice.to_owned(),
            sample_rate,
            streams,
            created: Instant::now(),
            chars: 0,
            heard: None,
            first_audio: None,
            dry: None,
            stalled: Duration::ZERO,
            chunks: 0,
            audio: Duration::ZERO,
            ended: None,
        }
    }

    /// Notes text given to the stream.
    pub fn heard(&mut self, bytes: usize) {
        self.chars += bytes;
        self.heard.get_or_insert_with(Instant::now);
    }

    pub fn send(&mut self, delivery: Delivery) -> Result<(), SendError<Delivery>> {
        let now = Instant::now();
        match &delivery {
            Delivery::Chunk(chunk) => {
                let length = Duration::from_secs_f64(chunk.audio.len() as f64 / f64::from(self.sample_rate));
                self.first_audio.get_or_insert(now);
                let dry = self.dry.unwrap_or(now);
                self.stalled += now.saturating_duration_since(dry);
                self.dry = Some(dry.max(now) + length);
                self.chunks += 1;
                self.audio += length;
            }
            Delivery::End(finished) => self.ended = Some((now, if *finished { "done" } else { "flushed" }.to_owned())),
            // A client that leaves once it has the end cancels a stream that is already done.
            Delivery::Error(_) if self.ended.as_ref().is_some_and(|(_, outcome)| outcome == "done") => {}
            Delivery::Error(error) => self.ended = Some((now, format!("{error:?}"))),
            Delivery::Mark { .. } | Delivery::Break { .. } | Delivery::Flushed(_) => {}
        }
        self.tx.send(delivery)
    }
}

impl Drop for Outlet {
    fn drop(&mut self) {
        let heard = self.heard.unwrap_or(self.created);
        let (ended, outcome) = self.ended.clone().map_or((None, "closed".to_owned()), |(at, outcome)| (Some(at), outcome));
        let took = ended.map_or(Duration::ZERO, |at| at.duration_since(heard));
        let speed = if took.is_zero() { 0.0 } else { self.audio.as_secs_f64() / took.as_secs_f64() };
        eprintln!(
            "{} stream id={} model={} voice={} streams={} chars={} wait_ms={} first_audio_ms={} total_ms={} audio_s={:.2} speed={speed:.1} chunks={} stalled_ms={} outcome={outcome:?}",
            stamp(),
            self.id,
            self.model,
            self.voice,
            self.streams,
            self.chars,
            millis(self.created, self.heard),
            millis(heard, self.first_audio),
            millis(heard, ended),
            self.audio.as_secs_f64(),
            self.chunks,
            self.stalled.as_millis(),
        );
    }
}

/// How often a busy loop reports.
const PULSE: Duration = Duration::from_secs(5);

/// A serving loop's load, logged every few seconds while it works: how many turns it took and
/// the slowest, the most streams it had generating and waiting for a place, and where a turn's
/// time went on average.
pub(crate) struct Pulse {
    name: &'static str,
    since: Instant,
    turns: u32,
    slowest: Duration,
    active: usize,
    waiting: usize,
    spent: Spent,
}

/// Where a loop's time went: queueing its next steps, waiting for the steps before them, and
/// waiting for first audio to be decoded.
#[derive(Clone, Copy, Default)]
pub(crate) struct Spent {
    pub queue: Duration,
    pub steps: Duration,
    pub first_audio: Duration,
}

impl Pulse {
    pub fn new(name: &'static str) -> Self {
        Self { name, since: Instant::now(), turns: 0, slowest: Duration::ZERO, active: 0, waiting: 0, spent: Spent::default() }
    }

    /// Notes a turn that took `took` with `active` streams generating and `waiting` queued.
    pub fn turn(&mut self, took: Duration, active: usize, waiting: usize, spent: Spent) {
        // A loop that rested starts a fresh period, so the rest is not counted as load.
        if self.turns == 0 {
            self.since = Instant::now() - took;
        }
        self.turns += 1;
        self.slowest = self.slowest.max(took);
        self.active = self.active.max(active);
        self.waiting = self.waiting.max(waiting);
        self.spent.queue += spent.queue;
        self.spent.steps += spent.steps;
        self.spent.first_audio += spent.first_audio;
        let mean = |total: Duration| total.as_secs_f64() * 1000.0 / f64::from(self.turns);
        let period = self.since.elapsed();
        if period >= PULSE {
            eprintln!(
                "{} load model={} turns_per_s={:.0} slowest_turn_ms={:.1} most_generating={} most_waiting={} queue_ms={:.1} steps_ms={:.1} first_audio_ms={:.1}",
                stamp(),
                self.name,
                f64::from(self.turns) / period.as_secs_f64(),
                self.slowest.as_secs_f64() * 1000.0,
                self.active,
                self.waiting,
                mean(self.spent.queue),
                mean(self.spent.steps),
                mean(self.spent.first_audio),
            );
            *self = Self::new(self.name);
        }
    }
}
