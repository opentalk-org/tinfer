use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use super::capture::{Capture, Kept};
use super::key::Key;
use super::{CacheFilter, Listed};
use crate::engine::Delivery;
use crate::engine::registry::{EntryId, variant_of};
use crate::metrics::METRICS;

/// How many requests seen once are remembered, eight bytes each. A request that comes again
/// after this many others is taken for a first one, which costs it one more rendering.
const SEEN: usize = 1 << 20;

/// What of an entry never changes, shared with a listing so that making one copies no text.
pub(crate) struct Stored {
    pub key: Key,
    pub bytes: usize,
    pub audio: Duration,
    events: Vec<Kept>,
}

struct Entry {
    stored: Arc<Stored>,
    hits: u64,
    /// The entry's place in `order`.
    used: u64,
    last_used: SystemTime,
}

/// What the cache knows of a request that came whole.
pub(crate) enum Found {
    /// Its deliveries, ended.
    Hit(Vec<Delivery>),
    /// It was asked for before and is worth keeping this time.
    Repeat,
    First,
}

/// Whole requests' audio by what they asked for, the least recently used dropped first once
/// their memory passes the budget. Owned by the coordinator thread.
pub(crate) struct Cache {
    max_bytes: usize,
    bytes: usize,
    entries: HashMap<u64, Entry>,
    /// Entry ids by when they were last used, oldest first.
    order: BTreeMap<u64, u64>,
    clock: u64,
    /// Requests asked for once. Most text is said once only, and keeping it would push out
    /// what is said again, so a request is kept from its second time on.
    seen: HashSet<u64>,
    seen_order: VecDeque<u64>,
    /// Counts removals asked for from outside; see `Capture::epoch`.
    pub epoch: u64,
}

impl Cache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            bytes: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            clock: 0,
            seen: HashSet::new(),
            seen_order: VecDeque::new(),
            epoch: 0,
        }
    }

    pub fn find(&mut self, key: &Key) -> Found {
        let id = key.id();
        if let Some(entry) = self.entries.get_mut(&id).filter(|entry| entry.stored.key == *key) {
            self.order.remove(&entry.used);
            self.clock += 1;
            entry.used = self.clock;
            entry.hits += 1;
            entry.last_used = SystemTime::now();
            self.order.insert(entry.used, id);
            METRICS.speech_cache_lookups.with_label_values(&["hit"]).inc();
            let deliveries = entry.stored.events.iter().map(Kept::delivery).chain([Delivery::End(true)]).collect();
            return Found::Hit(deliveries);
        }
        METRICS.speech_cache_lookups.with_label_values(&["miss"]).inc();
        // An id stays seen after its entry is made, so a deleted entry is kept again the
        // next time it is asked for.
        if !self.seen.insert(id) {
            return Found::Repeat;
        }
        self.seen_order.push_back(id);
        if self.seen_order.len() > SEEN {
            let oldest = self.seen_order.pop_front().expect("a full list has a first id");
            self.seen.remove(&oldest);
        }
        Found::First
    }

    /// Makes an entry of a finished stream's deliveries, in place of any with its id.
    pub fn insert(&mut self, capture: Capture) {
        let Capture { key, events, whole, epoch } = capture;
        assert!(whole, "only a stream that delivered all its audio is cached");
        let bytes = key.bytes() + events.iter().map(Kept::bytes).sum::<usize>();
        if epoch != self.epoch || bytes > self.max_bytes {
            return;
        }
        let id = key.id();
        self.take(id);
        while self.bytes + bytes > self.max_bytes {
            let (_, oldest) = self.order.pop_first().expect("a cache over its budget holds entries");
            self.take(oldest);
            METRICS.speech_cache_evictions.inc();
        }
        self.clock += 1;
        self.order.insert(self.clock, id);
        let audio = events.iter().map(Kept::audio).sum();
        let stored = Arc::new(Stored { key, bytes, audio, events });
        self.entries.insert(id, Entry { stored, hits: 0, used: self.clock, last_used: SystemTime::now() });
        self.bytes += bytes;
        METRICS.speech_cache_inserts.inc();
        METRICS.speech_cache_bytes.set(self.bytes as i64);
    }

    fn take(&mut self, id: u64) -> bool {
        let Some(entry) = self.entries.remove(&id) else { return false };
        self.order.remove(&entry.used);
        self.bytes -= entry.stored.bytes;
        METRICS.speech_cache_bytes.set(self.bytes as i64);
        true
    }

    /// Drops one entry, so that its request is rendered again; false when there is none.
    pub fn remove(&mut self, id: u64) -> bool {
        self.epoch += 1;
        self.take(id)
    }

    /// Drops the entries a filter names and says how many they were.
    pub fn purge(&mut self, filter: &CacheFilter) -> usize {
        self.epoch += 1;
        let model = filter.model.as_deref().map(variant_of);
        self.drop_where(|key| {
            let of_model = model.is_none_or(|(base, variant)| key.model == base && variant.is_none_or(|variant| key.variant.as_deref() == Some(variant)));
            of_model && filter.voice.as_deref().is_none_or(|voice| key.speaks(voice))
        })
    }

    /// Drops what removed model instances rendered: nothing asks for it again.
    pub fn forget(&mut self, instances: &[EntryId]) {
        self.drop_where(|key| instances.contains(&key.entry));
    }

    fn drop_where(&mut self, matches: impl Fn(&Key) -> bool) -> usize {
        let ids = self.entries.iter().filter(|(_, entry)| matches(&entry.stored.key)).map(|(id, _)| *id).collect::<Vec<_>>();
        for id in &ids {
            self.take(*id);
        }
        ids.len()
    }

    /// Every entry, the most recently used first, and the memory they take of the budget.
    pub fn list(&self) -> (Vec<Listed>, usize, usize) {
        let listed = self.order.values().rev().map(|id| {
            let entry = &self.entries[id];
            Listed { id: *id, stored: entry.stored.clone(), hits: entry.hits, last_used: entry.last_used }
        });
        (listed.collect(), self.bytes, self.max_bytes)
    }
}
