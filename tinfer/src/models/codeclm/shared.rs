//! What the engine's threads and the serve loop pass each other: text to say and streams
//! that closed one way, chunks of audio the other.

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use super::settings::Params;
use crate::{Alignment, AlignmentType, Error};

/// A text for the serve loop to say, or the longer text a paused take goes on with.
pub(super) struct Request {
    pub stream: u64,
    /// The unit its audio is reported under.
    pub unit: u64,
    pub text: String,
    pub voice: String,
    pub voice_path: PathBuf,
    /// The adapter its stream asked for, by name, and its file.
    pub adapter: Option<(String, PathBuf)>,
    /// The styles open where the unit starts and where it ends, by name.
    pub opens: Vec<String>,
    pub closes: Vec<String>,
    /// The text's tokens with its tags, and without them when the tags are guided.
    pub ids: Vec<i32>,
    pub plain: Option<Vec<i32>>,
    /// Each word's span of the text and its last token, when the export has the head that reads them.
    pub words: Vec<(std::ops::Range<usize>, usize)>,
    /// Whether the take follows its words: for timings, or to change its steering.
    pub timed: bool,
    /// Words to say before pausing for more text, when more may follow; none says it all.
    pub until: Option<usize>,
    pub alignment: AlignmentType,
    /// Changes of the tag guidance: each holds once so many of the unit's words are said.
    pub schedule: Vec<(usize, f32)>,
    pub params: Params,
    pub seed: u32,
}

pub(super) enum Command {
    Start(Box<Request>),
    /// The text of its stream's paused take with the words that came since.
    Extend(Box<Request>),
    Close(u64),
    /// Runs a voice's prefix into the cache now, so its first stream does not wait for it.
    Voice(String, PathBuf),
    /// Loads an adapter now, so its first stream does not wait for it.
    Adapter(String, PathBuf),
    /// Drops a removed voice from the cache.
    Forget(String),
    /// Drops a removed adapter from the device once no take runs with it, and the voices
    /// cached with it.
    ForgetAdapter(String),
}

/// Where a take stands after a chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Stage {
    Running,
    /// It said the words it was to say and waits for a longer text.
    Paused,
    Ended,
    /// Its voice or adapter was removed before it could start.
    Gone,
}

pub(super) struct Chunk {
    pub unit: u64,
    pub audio: Vec<f32>,
    pub alignment: Option<Alignment>,
    pub stage: Stage,
}

#[derive(Default)]
struct Board {
    commands: Vec<Command>,
    /// The chunks waiting for each stream that has asked for a unit and has not closed.
    chunks: HashMap<u64, VecDeque<Chunk>>,
    /// What stopped the serve loop; every later step reports it.
    failure: Option<String>,
    stopping: bool,
    /// When the serve loop last came for commands, which it does every turn.
    turned: Option<Instant>,
}

/// How long the serve loop may go without a turn before it counts as hung.
const STALL: Duration = Duration::from_secs(10);

/// One lock for both directions; neither side holds it while it works.
#[derive(Default)]
pub(super) struct Shared {
    board: Mutex<Board>,
    /// Signals the loop that commands wait.
    commands: Condvar,
    /// Signals steps that chunks wait.
    chunks: Condvar,
}

impl Shared {
    fn board(&self) -> std::sync::MutexGuard<'_, Board> {
        self.board.lock().expect("codeclm board lock poisoned")
    }

    pub fn send(&self, commands: Vec<Command>) {
        let mut board = self.board();
        for command in &commands {
            match command {
                Command::Start(request) => drop(board.chunks.entry(request.stream).or_default()),
                Command::Close(stream) => drop(board.chunks.remove(stream)),
                Command::Extend(_) | Command::Voice(..) | Command::Adapter(..) | Command::Forget(_) | Command::ForgetAdapter(_) => {}
            }
        }
        board.commands.extend(commands);
        self.commands.notify_one();
    }

    pub fn stop(&self) {
        self.board().stopping = true;
        self.commands.notify_one();
    }

    /// The commands sent since the last call, or none once the loop is to stop. An idle loop
    /// waits here for the next command.
    pub fn commands(&self, idle: bool) -> Option<Vec<Command>> {
        let mut board = self.board();
        board.turned = Some(Instant::now());
        if idle && board.commands.is_empty() && !board.stopping {
            board = self.commands.wait_timeout(board, Duration::from_millis(100)).expect("codeclm board lock poisoned").0;
        }
        (!board.stopping).then(|| std::mem::take(&mut board.commands))
    }

    /// Queues a chunk for its stream; a stream that closed meanwhile has no queue.
    pub fn deliver(&self, stream: u64, chunk: Chunk) {
        if let Some(chunks) = self.board().chunks.get_mut(&stream) {
            chunks.push_back(chunk);
        }
        self.chunks.notify_all();
    }

    /// What stopped the serve loop, or that it hangs: a turn takes milliseconds and an idle
    /// loop turns ten times a second, so one that has not turned for `STALL` waits on a GPU
    /// that no longer answers.
    pub fn health(&self) -> Result<(), Error> {
        let board = self.board();
        if let Some(failure) = &board.failure {
            return Err(Error::Inference(format!("codeclm serve loop stopped: {failure}")));
        }
        if board.turned.is_some_and(|turned| turned.elapsed() > STALL) {
            return Err(Error::Inference("codeclm serve loop hangs".into()));
        }
        Ok(())
    }

    /// Runs the serve loop so that a panic in it stops the model at once, as an error of the
    /// loop does: its streams end with the failure and are not left to wait for audio.
    pub fn guard(&self, serve: impl FnOnce()) {
        if catch_unwind(AssertUnwindSafe(serve)).is_err() {
            self.fail(&Error::Inference("the serve loop panicked".into()));
        }
    }

    pub fn fail(&self, error: &Error) {
        self.board().failure = Some(error.to_string());
        self.chunks.notify_all();
    }

    /// Waits up to `patience` for a chunk of one of `streams`, then takes for each stream the
    /// chunks of its first waiting unit, joined into one up to where its take pauses or ends.
    pub fn collect(&self, streams: &[u64], patience: Duration) -> Result<Vec<Option<Chunk>>, Error> {
        let mut board = self.board();
        let waiting = |board: &Board| board.failure.is_none() && !streams.iter().any(|stream| board.chunks.get(stream).is_some_and(|chunks| !chunks.is_empty()));
        if waiting(&board) {
            board = self.chunks.wait_timeout(board, patience).expect("codeclm board lock poisoned").0;
        }
        if let Some(failure) = &board.failure {
            return Err(Error::Inference(format!("codeclm serve loop stopped: {failure}")));
        }
        Ok(streams
            .iter()
            .map(|stream| {
                let chunks = board.chunks.get_mut(stream)?;
                let mut chunk = chunks.pop_front()?;
                while chunk.stage == Stage::Running && chunks.front().is_some_and(|next| next.unit == chunk.unit) {
                    let next = chunks.pop_front().expect("checked above");
                    chunk.stage = next.stage;
                    chunk.alignment = join(chunk.alignment, next.alignment, chunk.audio.len());
                    chunk.audio.extend(next.audio);
                }
                Some(chunk)
            })
            .collect())
    }
}

/// The timings of two chunks in a row as one: the second's start after `samples` of the first.
/// A chunk without timings, as the one that marks a pause, takes none from the other.
fn join(first: Option<Alignment>, second: Option<Alignment>, samples: usize) -> Option<Alignment> {
    let shift = samples as u64 * 1000 / 24_000;
    let second = second.map(|mut second| {
        for item in &mut second.items {
            item.start_ms += shift;
            item.end_ms += shift;
        }
        second
    });
    match (first, second) {
        (Some(mut first), Some(second)) => {
            first.items.extend(second.items);
            Some(first)
        }
        (first, second) => first.or(second),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_loop_is_unhealthy() {
        let shared = Shared::default();
        assert!(shared.health().is_ok());
        shared.commands(false);
        assert!(shared.health().is_ok());
        shared.fail(&Error::Inference("device lost".into()));
        assert!(shared.health().is_err());
    }
}
