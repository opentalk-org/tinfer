//! The voices a stream may name and the adapters it may ask for as variants of the model.
//! Every voice speaks with every adapter: a voice is a recording's text and codes, and what
//! an adapter changes of it is worked out when the two first meet.

use super::voice::Voice;
use crate::models::base::{AdapterFiles, Recording, Rescan, VoiceFiles};
use crate::models::codeclm::CodecLm;
use crate::models::codeclm::native::{MATRICES, check};
use crate::models::codeclm::shared::Command;
use crate::{Error, Result};

/// Every voice on disk as a command that runs it into the cache, and every adapter as one
/// that loads it. A file that is no voice, or an adapter's that does not fit the model, is
/// passed over, as one found while the model serves is: a file half copied must not keep
/// the model from loading, and a stream must not be given a voice that cannot speak.
pub(in crate::models::codeclm) fn preloads(voices: &VoiceFiles, adapters: &AdapterFiles, shapes: &[(usize, usize); MATRICES], rank: usize) -> Result<Vec<Command>> {
    let mut preloads = Vec::new();
    for (name, path) in voices.all() {
        match Voice::read(&path) {
            Ok(_) => preloads.push(Command::Voice(name, path)),
            Err(error) => {
                tracing::warn!(tts.model = "codeclm", tts.voice = name, error.message = %error, "Voice passed over");
                voices.pass(&name, &path)?;
            }
        }
    }
    if preloads.is_empty() {
        return Err(Error::Validation("codeclm has no voice file that reads as one".into()));
    }
    for adapter in adapters.all() {
        let weights = adapters.weights(&adapter);
        match check(&weights, shapes, rank) {
            Ok(_) => preloads.push(Command::Adapter(adapter, weights)),
            Err(error) => {
                tracing::warn!(tts.model = "codeclm", tts.adapter = adapter, error.message = %error, "Adapter passed over");
                adapters.pass(&adapter)?;
            }
        }
    }
    Ok(preloads)
}

impl CodecLm {
    /// Makes a voice from a recording.
    pub(in crate::models::codeclm) fn put_voice(&self, name: &str, recording: &Recording) -> Result<()> {
        if self.voices.path(name).is_ok() {
            return Err(Error::Validation(format!("voice exists: {name}")));
        }
        let path = self.voices.make(name, &self.voice_tool, recording)?;
        if let Err(error) = Voice::read(&path) {
            std::fs::remove_file(&path).map_err(|error| Error::Inference(error.to_string()))?;
            return Err(error);
        }
        self.shared.send(vec![Command::Voice(name.to_owned(), path.clone())]);
        self.voices.list(name, path)
    }

    pub(in crate::models::codeclm) fn drop_voice(&self, name: &str) -> Result<()> {
        self.voices.remove(name)?;
        self.shared.send(vec![Command::Forget(name.to_owned())]);
        Ok(())
    }

    /// Takes an uploaded adapter once its file is found to fit the model.
    pub(in crate::models::codeclm) fn put_adapter(&self, name: &str, weights: &[u8]) -> Result<()> {
        let path = self.adapters.make(name, weights)?;
        if let Err(error) = check(&path, &self.shapes, self.adapter_rank) {
            self.adapters.discard(name)?;
            return Err(error);
        }
        self.shared.send(vec![Command::Adapter(name.to_owned(), path)]);
        self.adapters.list(name);
        Ok(())
    }

    /// Removes an adapter. Takes that run with it finish with it; a request still waiting
    /// for it ends without audio.
    pub(in crate::models::codeclm) fn drop_adapter(&self, name: &str) -> Result<()> {
        self.adapters.remove(name)?;
        self.shared.send(vec![Command::ForgetAdapter(name.to_owned())]);
        Ok(())
    }

    /// Takes the voices and adapters copied into the model's folder since the last look and
    /// drops those deleted from it.
    pub(in crate::models::codeclm) fn rescan_folder(&self) -> Result<Rescan> {
        let (mut found, mut commands) = (Rescan::default(), Vec::new());
        let (fresh, gone) = self.adapters.changes()?;
        for adapter in gone {
            commands.push(Command::ForgetAdapter(adapter.clone()));
            found.removed.push(adapter);
        }
        for adapter in fresh {
            let weights = self.adapters.weights(&adapter);
            match check(&weights, &self.shapes, self.adapter_rank) {
                Ok(_) => {
                    commands.push(Command::Adapter(adapter.clone(), weights));
                    self.adapters.list(&adapter);
                    found.added.push(adapter);
                }
                Err(_) => {
                    self.adapters.pass(&adapter)?;
                    found.refused.push(adapter);
                }
            }
        }
        let (fresh, gone) = match self.voices.changes() {
            Ok(changes) => changes,
            // The adapters' changes are already taken from their folder: the loop is told of them.
            Err(error) => {
                self.shared.send(commands);
                return Err(error);
            }
        };
        for name in gone {
            commands.push(Command::Forget(name.clone()));
            found.removed.push(name);
        }
        for (name, path) in fresh {
            if Voice::read(&path).is_err() {
                // A voice whose file was replaced by one that is none is gone.
                if self.voices.path(&name).is_ok() {
                    commands.push(Command::Forget(name.clone()));
                }
                self.voices.pass(&name, &path)?;
                found.refused.push(name);
                continue;
            }
            // A file that replaces a voice's is another voice under its name.
            if self.voices.path(&name).is_ok() {
                commands.push(Command::Forget(name.clone()));
            }
            commands.push(Command::Voice(name.clone(), path.clone()));
            self.voices.list(&name, path)?;
            found.added.push(name);
        }
        self.shared.send(commands);
        Ok(found)
    }
}
