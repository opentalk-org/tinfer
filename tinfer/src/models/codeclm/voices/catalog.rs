//! The voices a stream may name and the adapters behind them: the model's own voices, and
//! those of each adapter, which speak with its weights. A voice's name is the only one of
//! its kind in the model, so a stream that names it has said which adapter it wants.

use std::path::PathBuf;

use super::voice::Voice;
use crate::models::base::{AdapterFiles, Recording, Rescan, VoiceFiles};
use crate::models::codeclm::CodecLm;
use crate::models::codeclm::native::{MATRICES, check};
use crate::models::codeclm::shared::Command;
use crate::{Error, Result};

/// Every voice on disk as a command that runs it into the cache, once every adapter's file
/// is found to fit the model and no voice is in two places.
pub(in crate::models::codeclm) fn preloads(voices: &VoiceFiles, adapters: &AdapterFiles, shapes: &[(usize, usize); MATRICES], rank: usize) -> Result<Vec<Command>> {
    let mut preloads = voices.all().into_iter().map(|(name, path)| Command::Voice(name, path, None)).collect::<Vec<_>>();
    for (adapter, _) in adapters.all() {
        let weights = adapters.weights(&adapter);
        check(&weights, shapes, rank)?;
        for (name, path) in adapters.voices(&adapter)?.all() {
            if voices.path(&name).is_ok() || adapters.find(&name).is_some_and(|(owner, _)| owner != adapter) {
                return Err(Error::Validation(format!("voice {name} of adapter {adapter} is also another's")));
            }
            preloads.push(Command::Voice(name, path, Some((adapter.clone(), weights.clone()))));
        }
    }
    Ok(preloads)
}

impl CodecLm {
    pub(in crate::models::codeclm) fn voice_names(&self) -> Vec<String> {
        let adapted = self.adapters.all().into_iter().flat_map(|(_, voices)| voices);
        self.voices.names().into_iter().chain(adapted).collect()
    }

    /// A voice's file and, when it belongs to an adapter, the adapter's name and file.
    pub(in crate::models::codeclm) fn locate(&self, voice: &str) -> Result<(PathBuf, Option<(String, PathBuf)>)> {
        match self.adapters.find(voice) {
            Some((adapter, path)) => {
                let weights = self.adapters.weights(&adapter);
                Ok((path, Some((adapter, weights))))
            }
            None => Ok((self.voices.path(voice)?, None)),
        }
    }

    /// Makes a voice from a recording, for the adapter `adapter` or as one of the model's own.
    pub(in crate::models::codeclm) fn put_voice(&self, adapter: Option<&str>, name: &str, recording: &Recording) -> Result<()> {
        if self.voice_names().iter().any(|voice| voice == name) {
            return Err(Error::Validation(format!("voice exists: {name}")));
        }
        let of_adapter = adapter.map(|adapter| self.adapters.voices(adapter)).transpose()?;
        let files = of_adapter.as_deref().unwrap_or(&self.voices);
        let path = files.make(name, &self.voice_tool, recording)?;
        if let Err(error) = Voice::read(&path) {
            std::fs::remove_file(&path).map_err(|error| Error::Inference(error.to_string()))?;
            return Err(error);
        }
        let adapter = adapter.map(|adapter| (adapter.to_owned(), self.adapters.weights(adapter)));
        self.shared.send(vec![Command::Voice(name.to_owned(), path.clone(), adapter)]);
        files.list(name, path)
    }

    pub(in crate::models::codeclm) fn drop_voice(&self, name: &str) -> Result<()> {
        match self.adapters.find(name) {
            Some((adapter, _)) => self.adapters.voices(&adapter)?.remove(name)?,
            None => self.voices.remove(name)?,
        }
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
        self.adapters.list(name)
    }

    /// Removes an adapter with its voices. Takes that run with it finish with it; a request
    /// still waiting for one of its voices ends without audio.
    pub(in crate::models::codeclm) fn drop_adapter(&self, name: &str) -> Result<()> {
        let voices = self.adapters.remove(name)?;
        let forgotten = voices.into_iter().map(Command::Forget).chain([Command::ForgetAdapter(name.to_owned())]);
        self.shared.send(forgotten.collect());
        Ok(())
    }

    /// Takes the voices and adapters copied into the model's folder since the last look and
    /// drops those deleted from it. An adapter's voices follow a look after the adapter.
    pub(in crate::models::codeclm) fn rescan_folder(&self) -> Result<Rescan> {
        let (mut found, mut commands) = (Rescan::default(), Vec::new());
        let (fresh, gone) = self.adapters.changes()?;
        for (adapter, voices) in gone {
            commands.extend(voices.iter().cloned().map(Command::Forget));
            commands.push(Command::ForgetAdapter(adapter.clone()));
            found.removed.extend(voices);
            found.removed.push(adapter);
        }
        for adapter in fresh {
            match check(&self.adapters.weights(&adapter), &self.shapes, self.adapter_rank) {
                Ok(_) => {
                    self.adapters.take(&adapter);
                    found.added.push(adapter);
                }
                Err(_) => {
                    self.adapters.pass(&adapter)?;
                    found.refused.push(adapter);
                }
            }
        }
        self.rescan_voices(None, &self.voices, &mut found, &mut commands)?;
        for (adapter, _) in self.adapters.all() {
            let voices = self.adapters.voices(&adapter)?;
            self.rescan_voices(Some(&adapter), &voices, &mut found, &mut commands)?;
        }
        self.shared.send(commands);
        Ok(found)
    }

    fn rescan_voices(&self, adapter: Option<&str>, files: &VoiceFiles, found: &mut Rescan, commands: &mut Vec<Command>) -> Result<()> {
        let (fresh, gone) = files.changes()?;
        for name in gone {
            commands.push(Command::Forget(name.clone()));
            found.removed.push(name);
        }
        for (name, path) in fresh {
            let replaced = files.path(&name).is_ok();
            // A name is one voice in the whole model, so a file that repeats one is no voice.
            let elsewhere = !replaced && self.voice_names().contains(&name);
            if elsewhere || Voice::read(&path).is_err() {
                files.pass(&name, &path)?;
                found.refused.push(name);
                continue;
            }
            if replaced {
                commands.push(Command::Forget(name.clone()));
            }
            let weights = adapter.map(|adapter| (adapter.to_owned(), self.adapters.weights(adapter)));
            commands.push(Command::Voice(name.clone(), path.clone(), weights));
            files.list(&name, path)?;
            found.added.push(name);
        }
        Ok(())
    }
}
