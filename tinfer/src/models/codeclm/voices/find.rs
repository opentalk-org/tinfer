//! What a request speaks with: the adapter it asked for on the device, and its voice's
//! prefix with that adapter in the cache. Either is read from its file when it is not there yet.

use std::path::PathBuf;

use crate::models::codeclm::native::Adapters;
use crate::models::codeclm::serve::Serve;
use crate::{Error, Result};

/// What was added to the model and is made ready before the next requests.
pub(in crate::models::codeclm) enum Preload {
    Voice(String, PathBuf),
    Adapter(String, PathBuf),
}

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
        let name = (request.voice.as_str(), request.adapter.as_ref().map(|(adapter, _)| adapter.as_str()));
        match self.voices.get(&mut self.lm, &self.network, &mut self.pool, with, name, &request.voice_path, room) {
            Ok(Some(voice)) => Ok(Found::Ready(voice, adapter)),
            Ok(None) => Ok(Found::Full),
            Err(error) => missing(error, &request.voice),
        }
    }

    /// Runs the voices that were added into the cache, as the model's own speaks them, and
    /// loads the adapters that were, one a turn while takes run. One there is no room for now, and a voice with an
    /// adapter, is there when a stream first asks for it. A file that is gone or is not what
    /// its place says is passed over: the request that asks for it ends alone, where a
    /// failure here would stop the model for every stream.
    pub(in crate::models::codeclm) fn preload(&mut self) -> Result<()> {
        while let Some(preload) = self.preloads.pop_front() {
            let (name, made) = match preload {
                Preload::Voice(name, path) => {
                    let made = self.voices.get(&mut self.lm, &self.network, &mut self.pool, None, (&name, None), &path, 0).map(drop);
                    (name, made)
                }
                Preload::Adapter(name, file) => {
                    let made = self.adapters.get(&mut self.lm, &self.network, &name, &file).map(drop);
                    (name, made)
                }
            };
            match made {
                Ok(()) => {}
                Err(Error::Validation(reason)) => tracing::warn!(tts.model = "codeclm", tts.file = name, error.message = %reason, "Preload passed over"),
                Err(error) => return Err(error),
            }
            // Running a voice in holds every take's next step back: one a turn while any speaks.
            if !self.takes.is_empty() {
                break;
            }
        }
        Ok(())
    }
}
