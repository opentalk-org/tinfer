//! A model's adapters as folders of its `adapters` folder. An adapter is weights that change
//! how the model speaks, in a file only the model reads, and the voices that speak with it:
//! a stream names a voice as ever, and the voice's adapter comes with it. The list is live:
//! an adapter added or removed while the model serves is there, or gone, for the next stream.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use super::voices::{Stamp, VoiceFiles, stamp};
use crate::{Error, Result};

/// An adapter's weights in its folder.
const WEIGHTS: &str = "adapter.safetensors";
/// Its voices' folder there.
const VOICES: &str = "voices";

pub struct AdapterFiles {
    folder: PathBuf,
    adapters: RwLock<BTreeMap<String, Arc<VoiceFiles>>>,
    /// The weights of folders that are not listed, as they were at the last look, and of
    /// those passed over as no adapters of the model.
    seen: Mutex<BTreeMap<String, Stamp>>,
    passed: Mutex<BTreeMap<String, Stamp>>,
}

impl AdapterFiles {
    /// The adapters in `folder`, which a model without any need not have.
    pub fn scan(folder: &Path) -> Result<Self> {
        let mut adapters = BTreeMap::new();
        if folder.is_dir() {
            for entry in fs::read_dir(folder).map_err(|error| Error::Validation(format!("{}: {error}", folder.display())))? {
                let path = entry.map_err(|error| Error::Validation(error.to_string()))?.path();
                if path.join(WEIGHTS).is_file() {
                    let name = path.file_name().expect("a folder entry has a name").to_string_lossy().into_owned();
                    adapters.insert(name, Arc::new(VoiceFiles::of_adapter(&path.join(VOICES))?));
                }
            }
        }
        Ok(Self { folder: folder.to_owned(), adapters: RwLock::new(adapters), seen: Mutex::default(), passed: Mutex::default() })
    }

    fn listed(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, Arc<VoiceFiles>>> {
        self.adapters.read().expect("adapter list lock poisoned")
    }

    /// Every adapter with the names of its voices.
    pub fn all(&self) -> Vec<(String, Vec<String>)> {
        self.listed().iter().map(|(name, voices)| (name.clone(), voices.names())).collect()
    }

    /// The file of adapter `name`'s weights.
    pub fn weights(&self, name: &str) -> PathBuf {
        self.folder.join(name).join(WEIGHTS)
    }

    pub fn voices(&self, name: &str) -> Result<Arc<VoiceFiles>> {
        self.listed().get(name).cloned().ok_or_else(|| Error::Catalog(format!("adapter not found: {name}")))
    }

    /// The adapter that has the voice `voice`, with the voice's file.
    pub fn find(&self, voice: &str) -> Option<(String, PathBuf)> {
        self.listed().iter().find_map(|(name, voices)| Some((name.clone(), voices.path(voice).ok()?)))
    }

    /// Writes the weights of a new adapter `name` and returns their file. The adapter is not
    /// listed until `list` is called, once the model has found the weights to be its own.
    pub fn make(&self, name: &str, weights: &[u8]) -> Result<PathBuf> {
        if name.is_empty() || !name.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_')) {
            return Err(Error::Validation("an adapter name is letters, digits, - and _".into()));
        }
        if self.listed().contains_key(name) {
            return Err(Error::Validation(format!("adapter exists: {name}")));
        }
        fs::create_dir_all(self.folder.join(name).join(VOICES)).map_err(|error| Error::Inference(error.to_string()))?;
        let path = self.weights(name);
        fs::write(&path, weights).map_err(|error| Error::Inference(error.to_string()))?;
        Ok(path)
    }

    pub fn list(&self, name: &str) -> Result<()> {
        let voices = Arc::new(VoiceFiles::of_adapter(&self.folder.join(name).join(VOICES))?);
        self.adapters.write().expect("adapter list lock poisoned").insert(name.to_owned(), voices);
        Ok(())
    }

    /// What changed in the folder since its adapters were listed. A folder that is new is
    /// returned once a second look finds its weights as the first did, as a file being
    /// copied grows between looks; it is not listed until `take` is called, or is passed over
    /// with `pass` when the weights are not the model's. Adapters whose folders are gone are
    /// unlisted and returned with their voices.
    pub fn changes(&self) -> Result<(Vec<String>, Vec<(String, Vec<String>)>)> {
        let mut now = BTreeMap::new();
        if self.folder.is_dir() {
            for entry in fs::read_dir(&self.folder).map_err(|error| Error::Validation(format!("{}: {error}", self.folder.display())))? {
                let path = entry.map_err(|error| Error::Validation(error.to_string()))?.path();
                if path.join(WEIGHTS).is_file() {
                    now.insert(path.file_name().expect("a folder entry has a name").to_string_lossy().into_owned(), stamp(&path.join(WEIGHTS))?);
                }
            }
        }
        let mut adapters = self.adapters.write().expect("adapter list lock poisoned");
        let gone = adapters.keys().filter(|name| !now.contains_key(*name)).cloned().collect::<Vec<_>>();
        let gone = gone.into_iter().map(|name| (name.clone(), adapters.remove(&name).expect("listed above").names())).collect();
        let mut seen = self.seen.lock().expect("adapter stamps lock poisoned");
        let passed = self.passed.lock().expect("adapter stamps lock poisoned");
        let settled = |(name, stamp): (&String, &Stamp)| !adapters.contains_key(name) && seen.get(name) == Some(stamp) && passed.get(name) != Some(stamp);
        let fresh = now.iter().filter(|entry| settled(*entry)).map(|(name, _)| name.clone()).collect();
        *seen = now;
        Ok((fresh, gone))
    }

    /// Lists an adapter that `changes` returned. Its voices are listed as `changes` of its
    /// voice files returns them.
    pub fn take(&self, name: &str) {
        let voices = Arc::new(VoiceFiles::unlisted(&self.folder.join(name).join(VOICES)));
        self.adapters.write().expect("adapter list lock poisoned").insert(name.to_owned(), voices);
    }

    /// Passes over a folder that `changes` returned whose weights are not the model's, until
    /// they are replaced.
    pub fn pass(&self, name: &str) -> Result<()> {
        self.passed.lock().expect("adapter stamps lock poisoned").insert(name.to_owned(), stamp(&self.weights(name))?);
        Ok(())
    }

    /// Deletes the folder of an adapter that `make` wrote and the model would not take.
    pub fn discard(&self, name: &str) -> Result<()> {
        fs::remove_dir_all(self.folder.join(name)).map_err(|error| Error::Inference(error.to_string()))
    }

    /// Unlists an adapter and deletes it with its voices, whose names it returns.
    pub fn remove(&self, name: &str) -> Result<Vec<String>> {
        let removed = self.adapters.write().expect("adapter list lock poisoned").remove(name);
        let voices = removed.ok_or_else(|| Error::Catalog(format!("adapter not found: {name}")))?.names();
        self.discard(name)?;
        Ok(voices)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::AdapterFiles;

    #[test]
    fn an_adapter_is_listed_with_its_voices_and_gone_once_removed() {
        let folder = std::env::temp_dir().join(format!("tinfer-adapters-{}", std::process::id()));
        fs::create_dir_all(folder.join("warm/voices")).unwrap();
        fs::write(folder.join("warm/adapter.safetensors"), b"weights").unwrap();
        fs::write(folder.join("warm/voices/maria.tinf"), b"voice").unwrap();
        let adapters = AdapterFiles::scan(&folder).unwrap();
        assert_eq!(adapters.all(), vec![("warm".to_owned(), vec!["maria".to_owned()])]);
        assert_eq!(adapters.find("maria").unwrap(), ("warm".to_owned(), folder.join("warm/voices/maria.tinf")));
        assert!(adapters.find("anna").is_none());

        assert!(adapters.make("warm", b"other").is_err());
        assert!(adapters.make("not a name", b"other").is_err());
        assert_eq!(adapters.make("cold", b"other").unwrap(), folder.join("cold/adapter.safetensors"));
        assert_eq!(adapters.all().len(), 1);
        adapters.list("cold").unwrap();
        assert_eq!(adapters.all()[0], ("cold".to_owned(), Vec::new()));

        assert_eq!(adapters.remove("warm").unwrap(), vec!["maria".to_owned()]);
        assert!(!folder.join("warm").exists());
        assert!(adapters.remove("warm").is_err());
        assert!(AdapterFiles::scan(&folder.join("missing")).unwrap().all().is_empty());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_folder_put_beside_the_adapters_is_found_with_its_voices_and_one_deleted_is_unlisted() {
        let folder = std::env::temp_dir().join(format!("tinfer-adapters-changes-{}", std::process::id()));
        fs::create_dir_all(folder.join("warm/voices")).unwrap();
        fs::write(folder.join("warm/adapter.safetensors"), b"weights").unwrap();
        let adapters = AdapterFiles::scan(&folder).unwrap();

        fs::create_dir_all(folder.join("cold/voices")).unwrap();
        fs::write(folder.join("cold/adapter.safetensors"), b"other").unwrap();
        fs::write(folder.join("cold/voices/anna.tinf"), b"voice").unwrap();
        assert_eq!(adapters.changes().unwrap().0, Vec::<String>::new(), "its weights may still be growing");
        assert_eq!(adapters.changes().unwrap().0, ["cold"]);
        adapters.take("cold");
        assert_eq!(adapters.changes().unwrap(), (Vec::new(), Vec::new()));
        let voices = adapters.voices("cold").unwrap();
        voices.changes().unwrap();
        assert_eq!(voices.changes().unwrap().0, [("anna".to_owned(), folder.join("cold/voices/anna.tinf"))]);

        fs::create_dir_all(folder.join("odd")).unwrap();
        fs::write(folder.join("odd/adapter.safetensors"), b"not ours").unwrap();
        adapters.changes().unwrap();
        assert_eq!(adapters.changes().unwrap().0, ["odd"]);
        adapters.pass("odd").unwrap();
        assert_eq!(adapters.changes().unwrap().0, Vec::<String>::new());

        fs::remove_dir_all(folder.join("warm")).unwrap();
        assert_eq!(adapters.changes().unwrap().1, [("warm".to_owned(), Vec::new())]);
        fs::remove_dir_all(folder).unwrap();
    }
}
