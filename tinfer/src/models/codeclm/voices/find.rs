//! What a request speaks with: its voice's prefix in the cache, and the adapter the voice
//! belongs to on the device. Either is read from its file when it is not there yet.

use crate::models::codeclm::native::Adapters;
use crate::models::codeclm::serve::Serve;
use crate::{Error, Result};

pub(in crate::models::codeclm) enum Found {
    /// The voice's place in the cache and its adapter's on the device.
    Ready(usize, Option<usize>),
    /// There is no room for them until takes finish.
    Full,
    /// The voice or its adapter was removed after the request was made.
    Gone,
}

/// What a lookup that failed means for its request: a file that is gone or no longer what
/// it was ends the request alone, anything else is the device failing.
fn missing(error: Error, voice: &str) -> Result<Found> {
    let Error::Validation(reason) = error else { return Err(error) };
    tracing::warn!(tts.model = "codeclm", tts.voice = voice, error.message = %reason, "Voice is gone");
    Ok(Found::Gone)
}

impl Serve {
    /// The voice and adapter of the waiting request at `position`, leaving `room` pages free.
    pub(in crate::models::codeclm) fn find(&mut self, position: usize, room: usize) -> Result<Found> {
        let request = &self.waiting[position];
        let adapter = match &request.adapter {
            Some((adapter, file)) => match self.adapters.get(&mut self.lm, &self.network, adapter, file) {
                Ok(Some(adapter)) => Some(adapter),
                Ok(None) => return Ok(Found::Full),
                Err(error) => return missing(error, &request.voice),
            },
            None => None,
        };
        let with: Option<(&Adapters, usize)> = adapter.map(|adapter| (&self.adapters, adapter));
        match self.voices.get(&mut self.lm, &self.network, &mut self.pool, with, &request.voice, &request.voice_path, room) {
            Ok(Some(voice)) => Ok(Found::Ready(voice, adapter)),
            Ok(None) => Ok(Found::Full),
            Err(error) => missing(error, &request.voice),
        }
    }

    /// Runs the voices that were added into the cache, each with its adapter. One there is
    /// no room for now is run when a stream first asks for it.
    pub(in crate::models::codeclm) fn preload(&mut self) -> Result<()> {
        while let Some((name, path, adapter)) = self.preloads.pop_front() {
            let adapter = match &adapter {
                Some((adapter, file)) => match self.adapters.get(&mut self.lm, &self.network, adapter, file)? {
                    Some(adapter) => Some((&self.adapters, adapter)),
                    None => continue,
                },
                None => None,
            };
            self.voices.get(&mut self.lm, &self.network, &mut self.pool, adapter, &name, &path, 0)?;
        }
        Ok(())
    }
}
