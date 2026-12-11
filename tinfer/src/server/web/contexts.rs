use std::collections::HashMap;

use super::wire::ChunkEncoder;
use crate::AsyncStream;
use crate::audio::AudioFormat;

pub(super) struct Context {
    pub id: String,
    pub stream: AsyncStream,
    pub encoder: ChunkEncoder,
    /// Its audio is not read yet: an earlier stream of its id still sends its own.
    waiting: bool,
}

/// Streams of a multi-stream session, keyed by a per-stream token. A context id can be
/// re-created while its previous stream is still finishing, so the id alone cannot route
/// a stream's deliveries.
#[derive(Default)]
pub(super) struct Contexts {
    current: HashMap<String, u64>,
    streams: HashMap<u64, Context>,
    next_token: u64,
}

impl Contexts {
    pub fn current(&self, id: &str) -> Option<&AsyncStream> {
        self.current.get(id).map(|token| &self.streams[token].stream)
    }

    /// Cloned so callers can await on each stream without holding a borrow of the session state.
    pub fn current_streams(&self) -> Vec<AsyncStream> {
        self.current.values().map(|token| self.streams[token].stream.clone()).collect()
    }

    /// Replaces any current stream for `id`; the replaced stream keeps its token until its pump
    /// ends. With the token, whether the stream is the only one of its id, whose audio may be
    /// read at once.
    pub fn insert(&mut self, id: String, stream: AsyncStream, format: AudioFormat) -> (u64, bool) {
        let token = self.next_token;
        self.next_token += 1;
        let waiting = self.streams.values().any(|context| context.id == id);
        self.current.insert(id.clone(), token);
        self.streams.insert(token, Context { id, stream, encoder: ChunkEncoder::new(format), waiting });
        (token, !waiting)
    }

    /// The oldest stream of `id` once none before it is left, to read its audio from here on.
    pub fn release(&mut self, id: &str) -> Option<(u64, AsyncStream)> {
        let (token, context) = self.streams.iter_mut().filter(|(_, context)| context.id == id).min_by_key(|(token, _)| **token)?;
        std::mem::take(&mut context.waiting).then(|| (*token, context.stream.clone()))
    }

    /// Whether `token`'s stream is still here: its pump may deliver once more after the
    /// session failed and removed it.
    pub fn has(&self, token: u64) -> bool {
        self.streams.contains_key(&token)
    }

    pub fn len(&self) -> usize {
        self.streams.len()
    }

    pub fn get_mut(&mut self, token: u64) -> &mut Context {
        self.streams.get_mut(&token).expect("a pump only delivers for a registered stream")
    }

    /// Removes a stream whose pump has ended and reports whether it was still its id's current stream.
    pub fn remove(&mut self, token: u64) -> (Context, bool) {
        let context = self.streams.remove(&token).expect("a pump ends once for a registered stream");
        let current = self.current.get(&context.id) == Some(&token);
        if current {
            self.current.remove(&context.id);
        }
        (context, current)
    }

    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    pub fn into_streams(self) -> impl Iterator<Item = AsyncStream> {
        self.streams.into_values().map(|context| context.stream)
    }
}
