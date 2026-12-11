//! Room in the key and value pool: what the running takes are expected to take of it yet,
//! pages under the rows to come, and what a take does while there are none.

use std::mem::offset_of;
use std::time::{Duration, Instant};

use super::admit::AHEAD;
use super::native::{PAGE, Slot, TABLE_PAGES};
use super::serve::Serve;
use super::take::{Take, Track};
use crate::Result;
use crate::log::of;
use crate::metrics::METRICS;

/// Rows a take is expected to record for `tokens` text tokens it has yet to say: a second, and
/// 0.4 s a token. Requests are let in by it, so it is the usual length and not the longest: a
/// take that needs more finds the pages or stops until there are some.
pub(super) fn expected_rows(tokens: usize) -> usize {
    25 + 10 * tokens
}

/// A take's time stopped without pages for its next rows.
#[derive(Default)]
pub(super) struct Wait {
    /// Since when it is stopped, while it is.
    pub since: Option<Instant>,
    pub total: Duration,
    /// It was ended where it stopped, as no other take would have given pages back.
    pub cut: bool,
}

impl Track {
    /// Pages for its prompt and the take's `rows` generated rows, within what a table lists.
    pub fn pages_for(&self, rows: usize) -> usize {
        (self.prompt() - self.own + rows).div_ceil(PAGE).min(TABLE_PAGES)
    }
}

impl Take {
    /// Pages it is expected to take yet, beyond those it has.
    pub fn pages_to_come(&self) -> usize {
        if self.ended || self.cancelled || self.pause.is_some() {
            return 0;
        }
        let rows = match &self.pointer {
            Some(pointer) => self.rows + expected_rows(pointer.ahead()),
            None => self.rows.max(expected_rows(self.ids.len())),
        };
        self.tracks.iter().map(|track| track.pages_for(rows + AHEAD).saturating_sub(track.pages.len())).sum()
    }
}

impl Serve {
    /// Pages under the rows each generating take may record before the host looks again. A
    /// take the pool has no pages for is held where it is until there are some: its listener
    /// hears a gap, and the take goes on from the same row.
    pub(super) fn grow(&mut self) -> Result<()> {
        // A take that paused for a longer text records nothing until that comes.
        for take in self.takes.iter_mut().filter(|take| take.ready.is_some() && !take.ended && !take.cancelled && !take.heard.wait.cut && take.pause.is_none()) {
            let short = |take: &Take| take.tracks.iter().map(|track| track.pages_for(take.rows + AHEAD).saturating_sub(track.pages.len())).collect::<Vec<_>>();
            let wanted = short(take);
            let pages = wanted.iter().sum::<usize>();
            while self.pool.free_pages() < pages && self.voices.evict(&mut self.pool) {}
            let room = self.pool.free_pages() >= pages;
            for (track, more) in take.tracks.iter_mut().zip(wanted).filter(|(_, more)| room && *more > 0) {
                track.pages.extend(self.pool.take(more).expect("free pages were counted"));
                self.pool.list(&mut self.lm, track.slot, &track.pages)?;
            }
            if room == take.heard.wait.since.is_none() {
                continue;
            }
            for track in &take.tracks {
                self.state.switch(&mut self.lm, track.slot, offset_of!(Slot, held), !room)?;
            }
            match take.heard.wait.since.take() {
                Some(since) => take.heard.wait.total += since.elapsed(),
                None => {
                    take.heard.wait.since = Some(Instant::now());
                    METRICS.cache_waits.with_label_values(&["paused"]).inc();
                    of(take.stream).in_scope(|| tracing::warn!(tts.take.unit = take.unit, tts.take.rows = take.rows, tts.cache.pages = self.pool.pages(), "Take waits for cache"));
                }
            }
        }
        self.cut()?;
        METRICS.cache_pages.set(self.pool.pages() as i64);
        METRICS.cache_free_pages.set(self.pool.free_pages() as i64);
        Ok(())
    }

    /// Ends the youngest held take when every take is held or rests. Pages come back when a
    /// take ends or its stream closes, so with none going on the held ones would wait for good.
    fn cut(&mut self) -> Result<()> {
        let held = |take: &Take| take.heard.wait.since.is_some() && !take.ended && !take.cancelled && take.pause.is_none();
        if self.takes.iter().any(|take| !held(take) && !take.resting) {
            return Ok(());
        }
        let Some(take) = self.takes.iter_mut().rfind(|take| held(take)) else { return Ok(()) };
        let since = take.heard.wait.since.take().expect("a held take waits");
        take.heard.wait.total += since.elapsed();
        take.heard.wait.cut = true;
        for track in &take.tracks {
            self.state.switch(&mut self.lm, track.slot, offset_of!(Slot, live), false)?;
        }
        METRICS.cache_waits.with_label_values(&["cut"]).inc();
        of(take.stream).in_scope(|| tracing::warn!(tts.take.unit = take.unit, tts.take.rows = take.rows, "Take cut for cache"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Track;

    #[test]
    fn pages_cover_the_prompt_and_the_rows() {
        let track = Track { slot: 0, tokens: vec![0; 20], codes: vec![[0; 8]; 10], own: 0, filled: 0, pages: Vec::new() };
        assert_eq!((track.pages_for(34), track.pages_for(35), track.pages_for(100_000)), (1, 2, 48));
        // Rows it generated and runs again with a longer text are counted once.
        let again = Track { own: 6, ..track };
        assert_eq!((again.pages_for(40), again.pages_for(41)), (1, 2));
    }
}
