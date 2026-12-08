//! Everything a step runs on the device, behind one lock: the pool's pages and tables, the
//! cached voices, the passes that fill text in and sample rows, and the codec.

use std::path::Path;

use super::align::Head;
use super::native::{CODEBOOK_SIZE, CODEBOOKS, HIDDEN, Network, PAGE, Pool, RowInput, forward};
use super::sampling::sample_row;
use super::take::{Take, Track};
use super::voice::Voice;
use crate::gpu::Gpu;
use crate::{Error, Result};

/// Voices kept in the pool at once; the one unused longest makes room for a new one.
pub(super) const VOICE_TABLES: usize = 16;
/// Text and voice rows one pass fills in beside the rows it samples.
pub(super) const FILL_ROWS: usize = 128;

/// A voice's prefix in the pool, filled in once and read by every take of the voice.
struct Cached {
    name: String,
    pages: Vec<u32>,
    length: usize,
    /// Takes reading it now; it stays while there are any.
    users: usize,
    used: u64,
}

pub(super) struct Runner {
    pub(super) gpu: Gpu,
    pool: Pool,
    /// Tables no take holds.
    tables: Vec<usize>,
    /// Voice `index` lists its pages in table `voice_base + index`.
    voices: Vec<Option<Cached>>,
    voice_base: usize,
    clock: u64,
    /// Pages running takes may still ask for; no one else may take them.
    reserved: usize,
    /// Takes started and not released.
    running: usize,
}

/// What a new take needs from the runner.
pub(super) struct Start<'a> {
    pub voice: &'a str,
    pub path: &'a Path,
    pub tagged: Vec<i32>,
    pub plain: Option<Vec<i32>>,
}

/// The tables and voice a take was given.
pub(super) struct Granted {
    pub voice: usize,
    pub prefix_length: usize,
    pub tagged: Track,
    pub plain: Option<Track>,
}

impl Runner {
    pub fn new(gpu: Gpu, pool: Pool, stream_tables: usize) -> Self {
        let voices = (0..VOICE_TABLES).map(|_| None).collect();
        Self { gpu, pool, tables: (0..stream_tables).rev().collect(), voices, voice_base: stream_tables, clock: 0, reserved: 0, running: 0 }
    }

    fn spare_pages(&self) -> usize {
        self.pool.free_pages().saturating_sub(self.reserved)
    }

    /// Drops the voice unused longest that no take reads; false when there is none.
    fn evict(&mut self) -> bool {
        let idle = self
            .voices
            .iter()
            .enumerate()
            .filter_map(|(index, voice)| voice.as_ref().filter(|voice| voice.users == 0).map(|voice| (voice.used, index)));
        let Some((_, index)) = idle.min() else { return false };
        self.pool.give(self.voices[index].take().expect("an idle voice is cached").pages);
        true
    }

    /// The cached voice `name`, filling its prefix in first when it is not cached; none when
    /// the pool has no room for it until running takes finish.
    fn voice(&mut self, network: &Network, name: &str, path: &Path) -> Result<Option<usize>> {
        self.clock += 1;
        if let Some(index) = self.voices.iter().position(|voice| voice.as_ref().is_some_and(|voice| voice.name == name)) {
            self.voices[index].as_mut().expect("found above").used = self.clock;
            return Ok(Some(index));
        }
        let voice = Voice::read(path)?;
        let needed = voice.length().div_ceil(PAGE);
        while self.spare_pages() < needed || self.voices.iter().all(Option::is_some) {
            if !self.evict() {
                return Ok(None);
            }
        }
        let index = self.voices.iter().position(Option::is_none).expect("a voice table is free");
        let pages = self.pool.take(needed).expect("spare pages were counted");
        let table = (self.voice_base + index) as i32;
        self.pool.list(&mut self.gpu, table as usize, &pages)?;
        let trash = self.pool.trash() as i32;
        let text = voice.tokens.iter().map(|token| (*token, [0; CODEBOOKS]));
        let rows = text
            .chain(voice.codes.iter().map(|codes| (-1, *codes)))
            .enumerate()
            .map(|(position, (token, codes))| RowInput {
                token,
                codes,
                prefix_table: trash,
                prefix_length: 0,
                own_table: table,
                position: position as i32,
            })
            .collect::<Vec<_>>();
        for rows in rows.chunks(FILL_ROWS) {
            forward(&mut self.gpu, network, &self.pool, rows, 0, false)?;
        }
        self.voices[index] = Some(Cached { name: name.to_owned(), pages, length: voice.length(), users: 0, used: self.clock });
        Ok(Some(index))
    }

    /// The voice of a new take and room for `needed` more pages, evicting idle voices for it;
    /// none when the pool has no room.
    fn admit(&mut self, network: &Network, start: &Start, needed: usize) -> Result<Option<usize>> {
        let Some(voice) = self.voice(network, start.voice, start.path)? else { return Ok(None) };
        // The voice is in use from here, so making room cannot evict it.
        self.voices[voice].as_mut().expect("the voice was just cached").users += 1;
        while self.spare_pages() < needed {
            if !self.evict() {
                self.voices[voice].as_mut().expect("still cached").users -= 1;
                return Ok(None);
            }
        }
        Ok(Some(voice))
    }

    /// Gives a new take its voice and tables, reserving the pages it may grow to; none when
    /// it has to wait for running takes to finish.
    pub fn start(&mut self, network: &Network, start: Start, rows: usize) -> Result<Option<Granted>> {
        let needed =
            (start.tagged.len() + rows).div_ceil(PAGE) + start.plain.as_ref().map_or(0, |plain| (plain.len() + rows).div_ceil(PAGE));
        let Some(voice) = self.admit(network, &start, needed)? else {
            // With nothing running, nothing will ever make room.
            return match self.running {
                0 => Err(Error::Validation("codeclm cache_gb is too small for this voice and text".into())),
                _ => Ok(None),
            };
        };
        let prefix_length = self.voices[voice].as_ref().expect("the voice was just cached").length;
        self.reserved += needed;
        self.running += 1;
        let mut track = |tokens: Vec<i32>| Track::new(self.tables.pop().expect("two tables per unit of the batch"), tokens);
        Ok(Some(Granted { voice, prefix_length, tagged: track(start.tagged), plain: start.plain.map(track) }))
    }

    /// Takes back everything a finished or abandoned take held.
    pub fn release(&mut self, mut take: Take) {
        self.reserved -= take.reserved();
        self.running -= 1;
        self.voices[take.voice].as_mut().expect("a take's voice stays cached").users -= 1;
        for track in take.tracks() {
            self.tables.push(track.table);
            self.pool.give(std::mem::take(&mut track.pages));
        }
    }

    /// The row of `track` at its next position, with a page under it.
    fn row(&mut self, track: &mut Track, token: i32, codes: [i32; CODEBOOKS], voice: usize, prefix_length: usize) -> Result<RowInput> {
        if track.length == track.pages.len() * PAGE {
            track.pages.extend(self.pool.take(1).expect("a take's pages are reserved"));
            self.reserved -= 1;
            self.pool.list(&mut self.gpu, track.table, &track.pages)?;
        }
        let row = RowInput {
            token,
            codes,
            prefix_table: (self.voice_base + voice) as i32,
            prefix_length: prefix_length as i32,
            own_table: track.table as i32,
            position: track.length as i32,
        };
        track.length += 1;
        Ok(row)
    }

    /// One pass over every live take: a take whose text is in the pool feeds its last row back
    /// and samples the next; the others fill their text in, at most `FILL_ROWS` rows in all,
    /// and sample their first row with their last token. With a `head`, takes that report
    /// timings learn how far into their words each sampled row is. False when no take had a
    /// row to run.
    pub fn pass(&mut self, network: &Network, head: Option<&Head>, takes: &mut [&mut Take]) -> Result<bool> {
        let mut sampled = Vec::new();
        let mut filled = Vec::new();
        // The take and token of each filled row that may be a word's key.
        let mut texts = Vec::new();
        let mut readers = Vec::new();
        for (index, take) in takes.iter_mut().enumerate().filter(|(_, take)| take.live) {
            let (voice, prefix, next) = (take.voice, take.prefix_length, take.next);
            // The last token waits until every track can run it in the same pass.
            for (twin, track) in take.tracks().enumerate() {
                while track.filled + 1 < track.tokens.len() && filled.len() < FILL_ROWS {
                    filled.push(self.row(track, track.tokens[track.filled], [0; CODEBOOKS], voice, prefix)?);
                    texts.push((twin == 0).then_some((index, track.filled)));
                    track.filled += 1;
                }
            }
            if take.tracks().any(|track| track.filled + 1 < track.tokens.len()) {
                continue;
            }
            for track in take.tracks() {
                let token = if next.is_some() { -1 } else { track.tokens[track.filled] };
                sampled.push(self.row(track, token, next.unwrap_or([0; CODEBOOKS]), voice, prefix)?);
            }
            readers.push(index);
        }
        if sampled.is_empty() && filled.is_empty() {
            return Ok(false);
        }
        let read = sampled.len();
        sampled.extend(filled);
        let pointing = head.filter(|_| takes.iter().any(|take| take.pointer.is_some()));
        let outputs = forward(&mut self.gpu, network, &self.pool, &sampled, read, pointing.is_some())?;
        if let Some(head) = pointing {
            let hidden = |row: usize| &outputs.middle[row * HIDDEN..][..HIDDEN];
            for (row, (take, token)) in texts.iter().enumerate().filter_map(|(row, text)| text.map(|text| (read + row, text))) {
                if let Some(pointer) = &mut takes[take].pointer {
                    pointer.key(head, token, hidden(row));
                }
            }
            // A take's first sampled row is its tagged track's; its twin's follows it.
            let mut row = 0;
            let mut rows = Vec::new();
            for index in &readers {
                if let Some(pointer) = &takes[*index].pointer {
                    rows.push((*index, hidden(row), pointer.keys.clone()));
                }
                row += 1 + usize::from(takes[*index].plain.is_some());
            }
            let said = head.said(&rows.iter().map(|(_, hidden, keys)| (*hidden, keys.as_slice())).collect::<Vec<_>>());
            for ((index, _, _), said) in rows.iter().zip(said) {
                takes[*index].pointer.as_mut().expect("checked above").advance(said);
            }
        }
        let width = CODEBOOKS * CODEBOOK_SIZE;
        let mut logits = outputs.logits.chunks_exact(width);
        for index in readers {
            let take = &mut *takes[index];
            let tagged = logits.next().expect("a row of logits per sampled row");
            let sampled = match &take.plain {
                Some(_) => {
                    let plain = logits.next().expect("a row of logits per sampled row");
                    let guided =
                        plain.iter().zip(tagged).map(|(plain, tagged)| plain + take.guidance * (tagged - plain)).collect::<Vec<_>>();
                    sample_row(&guided, take.temperature, take.top_k, &mut take.random)
                }
                None => sample_row(tagged, take.temperature, take.top_k, &mut take.random),
            };
            let (row, more) = take.delay.accept(sampled);
            take.rows.push(row);
            take.live = more && take.rows.len() < take.row_limit();
            take.next = Some(row);
            for track in take.tracks() {
                track.filled = track.tokens.len();
            }
        }
        Ok(true)
    }
}
