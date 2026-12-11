//! Voices kept in the pool: a voice's prefix is run once into pages of its own, which every
//! take of the voice reads. The voice unused longest makes room for a new one.

use std::path::Path;
use std::time::{Duration, Instant};

mod catalog;
mod find;
mod voice;

pub(super) use catalog::preloads;
pub(super) use find::{Found, Preload};

use super::native::{Adapters, CODEBOOKS, Network, PAGE, Pool, RowInput, forward};
use voice::Voice;
use crate::Result;
use crate::gpu::Gpu;

/// How long a request waits for a voice's table while others go before it.
const PATIENCE: Duration = Duration::from_secs(2);

/// Rows of a pass while a voice's prefix is filled in.
pub(super) const VOICE_ROWS: usize = 128;

struct Cached {
    name: String,
    /// The adapter its prefix was run with: a voice is cached once for each it speaks with.
    adapter: Option<String>,
    pages: Vec<u32>,
    length: usize,
    /// Takes reading it now; it stays while there are any.
    users: usize,
    used: u64,
}

pub(super) struct Voices {
    cached: Vec<Option<Cached>>,
    /// Voice `index` lists its pages in table `first_table + index`.
    first_table: usize,
    clock: u64,
    /// The stream whose request waits for a table while every voice is read by a take, and since when.
    crowded: Option<(u64, Instant)>,
}

impl Voices {
    /// Keeps `count` voices at once, in the tables from `first_table` on.
    pub fn new(first_table: usize, count: usize) -> Self {
        Self { cached: (0..count).map(|_| None).collect(), first_table, clock: 0, crowded: None }
    }

    pub fn table(&self, voice: usize) -> usize {
        self.first_table + voice
    }

    pub fn length(&self, voice: usize) -> usize {
        self.cached[voice].as_ref().expect("a voice in use is cached").length
    }

    pub fn hold(&mut self, voice: usize) {
        self.cached[voice].as_mut().expect("a voice in use is cached").users += 1;
    }

    pub fn release(&mut self, voice: usize) {
        let cached = self.cached[voice].as_mut().expect("a voice in use is cached");
        cached.users -= 1;
        if cached.users == 0 {
            self.crowded = None;
        }
    }

    /// Whether `name` with `adapter` is cached, so that a request for it needs no table.
    pub fn has(&self, name: &str, adapter: Option<&str>) -> bool {
        self.cached.iter().flatten().any(|voice| voice.name == name && voice.adapter.as_deref() == adapter)
    }

    /// Whether the request of `stream`, which found no room, waits for a voice's table and has
    /// not waited `PATIENCE` for it: until then requests for cached voices go before it, after
    /// that they wait behind it, so that the takes that keep the tables busy run out.
    pub fn patient(&mut self, stream: u64) -> bool {
        if !self.cached.iter().all(|voice| voice.as_ref().is_some_and(|voice| voice.users > 0)) {
            return false;
        }
        let since = match self.crowded {
            Some((waiting, since)) if waiting == stream => since,
            _ => Instant::now(),
        };
        self.crowded = Some((stream, since));
        since.elapsed() < PATIENCE
    }

    /// Makes a removed voice's cached prefixes unfindable: takes that read one finish with
    /// it, then it is the first to make room.
    pub fn forget(&mut self, name: &str) {
        for voice in self.cached.iter_mut().flatten().filter(|voice| voice.name == name) {
            voice.name.clear();
            voice.used = 0;
        }
    }

    /// Drops the voice unused longest that no take reads; false when there is none.
    pub fn evict(&mut self, pool: &mut Pool) -> bool {
        let idle = self.cached.iter().enumerate().filter_map(|(index, voice)| Some((voice.as_ref().filter(|voice| voice.users == 0)?.used, index)));
        let Some((_, index)) = idle.min() else { return false };
        pool.give(self.cached[index].take().expect("an idle voice is cached").pages);
        true
    }

    /// Makes what is cached with a removed adapter unfindable, as `forget` does for a voice.
    pub fn forget_adapter(&mut self, name: &str) {
        for voice in self.cached.iter_mut().flatten().filter(|voice| voice.adapter.as_deref() == Some(name)) {
            voice.name.clear();
            voice.used = 0;
        }
    }

    /// The cached voice `name` with the adapter named beside it, running its prefix first
    /// with `adapter` when it is not cached, and leaving `spare` pages free; none when the
    /// pool has no room for it until takes finish.
    pub fn get(&mut self, gpu: &mut Gpu, network: &Network, pool: &mut Pool, adapter: Option<(&Adapters, usize)>, (name, with): (&str, Option<&str>), path: &Path, spare: usize) -> Result<Option<usize>> {
        self.clock += 1;
        if let Some(index) = self.cached.iter().position(|voice| voice.as_ref().is_some_and(|voice| voice.name == name && voice.adapter.as_deref() == with)) {
            self.cached[index].as_mut().expect("found above").used = self.clock;
            return Ok(Some(index));
        }
        let voice = Voice::read(path)?;
        let needed = voice.length().div_ceil(PAGE);
        while pool.free_pages() < needed + spare || self.cached.iter().all(Option::is_some) {
            if !self.evict(pool) {
                return Ok(None);
            }
        }
        let index = self.cached.iter().position(Option::is_none).expect("a voice table is free");
        let pages = pool.take(needed).expect("free pages were counted");
        let table = self.table(index) as i32;
        pool.list(gpu, table as usize, &pages)?;
        let trash = pool.trash() as i32;
        let text = voice.tokens.iter().map(|token| (*token, [0; CODEBOOKS]));
        let rows = text
            .chain(voice.codes.iter().map(|codes| (-1, *codes)))
            .enumerate()
            .map(|(position, (token, codes))| RowInput { token, codes, prefix_table: trash, prefix_length: 0, own_table: table, position: position as i32 })
            .collect::<Vec<_>>();
        for rows in rows.chunks(VOICE_ROWS) {
            let adapters = adapter.map(|(adapters, adapter)| (adapters, vec![adapter as i32; rows.len()]));
            forward(gpu, network, pool, rows, 0, false, adapters.as_ref().map(|(adapters, of_rows)| (*adapters, of_rows.as_slice())))?;
        }
        self.cached[index] = Some(Cached { name: name.to_owned(), adapter: with.map(str::to_owned), pages, length: voice.length(), users: 0, used: self.clock });
        Ok(Some(index))
    }
}
