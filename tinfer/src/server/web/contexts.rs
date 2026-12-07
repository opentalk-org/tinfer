use std::collections::HashMap;

use super::wire::ChunkEncoder;
use crate::AsyncStream;
use crate::audio::AudioFormat;

pub(super) struct Context {
    pub id: String,
    pub stream: AsyncStream,
    pub encoder: ChunkEncoder,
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

    /// Replaces any current stream for `id`; the replaced stream keeps its token until its pump ends.
    pub fn insert(&mut self, id: String, stream: AsyncStream, format: AudioFormat) -> u64 {
        let token = self.next_token;
        self.next_token += 1;
        self.current.insert(id.clone(), token);
        self.streams.insert(token, Context { id, stream, encoder: ChunkEncoder::new(format) });
        token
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
