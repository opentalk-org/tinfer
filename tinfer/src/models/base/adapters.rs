//! A model's adapters as folders of its `adapters` folder. An adapter is weights that change
//! how the model speaks, in a file only the model reads; it is a variant of the model, which
//! a stream asks for by name and speaks with any of the model's voices. The list is live: an
//! adapter added or removed while the model serves is there, or gone, for the next stream.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use super::voices::{Stamp, stamp};
use crate::{Error, Result};

/// An adapter's weights in its folder.
const WEIGHTS: &str = "adapter.safetensors";

pub struct AdapterFiles {
    folder: PathBuf,
    adapters: RwLock<BTreeSet<String>>,
    /// The weights of folders that are not listed, as they were at the last look, and of
    /// those passed over as no adapters of the model.
    seen: Mutex<BTreeMap<String, Stamp>>,
    passed: Mutex<BTreeMap<String, Stamp>>,
    /// The listed adapters whose weights the last look did not find.
    missed: Mutex<BTreeSet<String>>,
}

impl AdapterFiles {
    /// The adapters in `folder`, which a model without any need not have.
    pub fn scan(folder: &Path) -> Result<Self> {
        let adapters = Self::read(folder)?.into_keys().collect();
        Ok(Self { folder: folder.to_owned(), adapters: RwLock::new(adapters), seen: Mutex::default(), passed: Mutex::default(), missed: Mutex::default() })
    }

    /// The folders of `folder` that hold weights, each with its weights' stamp. A folder that
    /// cannot be read is an error and not an empty one, which would read as every adapter
    /// deleted.
    fn read(folder: &Path) -> Result<BTreeMap<String, Stamp>> {
        let mut found = BTreeMap::new();
        let unreadable = |path: &Path, error: std::io::Error| Error::Validation(format!("{}: {error}", path.display()));
        let entries = match fs::read_dir(folder) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(found),
            Err(error) => return Err(unreadable(folder, error)),
        };
        for entry in entries {
            let path = entry.map_err(|error| unreadable(folder, error))?.path();
            let weights = path.join(WEIGHTS);
            match fs::metadata(&weights) {
                Ok(data) if data.is_file() => found.insert(path.file_name().expect("a folder entry has a name").to_string_lossy().into_owned(), stamp(&weights)?),
                Ok(_) => None,
                Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => None,
                Err(error) => return Err(unreadable(&weights, error)),
            };
        }
        Ok(found)
    }

    pub fn all(&self) -> Vec<String> {
        self.adapters.read().expect("adapter list lock poisoned").iter().cloned().collect()
    }

    /// The file of adapter `name`'s weights.
    pub fn weights(&self, name: &str) -> PathBuf {
        self.folder.join(name).join(WEIGHTS)
    }

    /// Writes the weights of a new adapter `name` and returns their file. The adapter is not
    /// listed until `list` is called, once the model has found the weights to be its own.
    pub fn make(&self, name: &str, weights: &[u8]) -> Result<PathBuf> {
        if name.is_empty() || !name.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_')) {
            return Err(Error::Validation("an adapter name is letters, digits, - and _".into()));
        }
        if self.all().iter().any(|listed| listed == name) {
            return Err(Error::Validation(format!("adapter exists: {name}")));
        }
        fs::create_dir_all(self.folder.join(name)).map_err(|error| Error::Inference(error.to_string()))?;
        let path = self.weights(name);
        fs::write(&path, weights).map_err(|error| Error::Inference(error.to_string()))?;
        Ok(path)
    }

    /// Lists an adapter that `make` wrote or `changes` returned.
    pub fn list(&self, name: &str) {
        self.adapters.write().expect("adapter list lock poisoned").insert(name.to_owned());
    }

    /// What changed in the folder since its adapters were listed: the new and the gone. A
    /// folder that is new is returned once a second look finds its weights as the first did,
    /// as a file being copied grows between looks; it is not listed until `list` is called,
    /// or is passed over with `pass` when the weights are not the model's. Adapters whose
    /// weights two looks in a row did not find are unlisted: a folder on a network can be
    /// listed short for a moment.
    pub fn changes(&self) -> Result<(Vec<String>, Vec<String>)> {
        let now = Self::read(&self.folder)?;
        let mut adapters = self.adapters.write().expect("adapter list lock poisoned");
        let mut missed = self.missed.lock().expect("adapter stamps lock poisoned");
        let missing = adapters.iter().filter(|name| !now.contains_key(*name)).cloned().collect::<BTreeSet<_>>();
        let gone = missing.intersection(&missed).cloned().collect::<Vec<_>>();
        adapters.retain(|name| !gone.contains(name));
        *missed = missing;
        let mut seen = self.seen.lock().expect("adapter stamps lock poisoned");
        let passed = self.passed.lock().expect("adapter stamps lock poisoned");
        let settled = |(name, stamp): (&String, &Stamp)| !adapters.contains(name) && seen.get(name) == Some(stamp) && passed.get(name) != Some(stamp);
        let fresh = now.iter().filter(|entry| settled(*entry)).map(|(name, _)| name.clone()).collect();
        *seen = now;
        Ok((fresh, gone))
    }

    /// Passes over a folder whose weights are not the model's, until they are replaced: one
    /// that `changes` returned, or one that `scan` listed, which it is unlisted as.
    pub fn pass(&self, name: &str) -> Result<()> {
        self.passed.lock().expect("adapter stamps lock poisoned").insert(name.to_owned(), stamp(&self.weights(name))?);
        self.adapters.write().expect("adapter list lock poisoned").remove(name);
        Ok(())
    }

    /// Deletes the folder of an adapter that `make` wrote and the model would not take.
    pub fn discard(&self, name: &str) -> Result<()> {
        fs::remove_dir_all(self.folder.join(name)).map_err(|error| Error::Inference(error.to_string()))
    }

    /// Unlists an adapter and deletes it.
    pub fn remove(&self, name: &str) -> Result<()> {
        if !self.adapters.write().expect("adapter list lock poisoned").remove(name) {
            return Err(Error::Catalog(format!("adapter not found: {name}")));
        }
        self.discard(name)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::AdapterFiles;

    #[test]
    fn an_adapter_is_listed_once_taken_and_gone_once_removed() {
        let folder = std::env::temp_dir().join(format!("tinfer-adapters-{}", std::process::id()));
        fs::create_dir_all(folder.join("warm")).unwrap();
        fs::write(folder.join("warm/adapter.safetensors"), b"weights").unwrap();
        let adapters = AdapterFiles::scan(&folder).unwrap();
        assert_eq!(adapters.all(), ["warm"]);

        assert!(adapters.make("warm", b"other").is_err());
        assert!(adapters.make("not a name", b"other").is_err());
        assert_eq!(adapters.make("cold", b"other").unwrap(), folder.join("cold/adapter.safetensors"));
        assert_eq!(adapters.all(), ["warm"]);
        adapters.list("cold");
        assert_eq!(adapters.all(), ["cold", "warm"]);

        adapters.remove("warm").unwrap();
        assert!(!folder.join("warm").exists());
        assert!(adapters.remove("warm").is_err());
        assert!(AdapterFiles::scan(&folder.join("missing")).unwrap().all().is_empty());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_folder_put_beside_the_adapters_is_found_and_one_deleted_is_unlisted() {
        let folder = std::env::temp_dir().join(format!("tinfer-adapters-changes-{}", std::process::id()));
        fs::create_dir_all(folder.join("warm")).unwrap();
        fs::write(folder.join("warm/adapter.safetensors"), b"weights").unwrap();
        let adapters = AdapterFiles::scan(&folder).unwrap();

        fs::create_dir_all(folder.join("cold")).unwrap();
        fs::write(folder.join("cold/adapter.safetensors"), b"other").unwrap();
        assert_eq!(adapters.changes().unwrap().0, Vec::<String>::new(), "its weights may still be growing");
        assert_eq!(adapters.changes().unwrap().0, ["cold"]);
        adapters.list("cold");
        assert_eq!(adapters.changes().unwrap(), (Vec::new(), Vec::new()));

        fs::create_dir_all(folder.join("odd")).unwrap();
        fs::write(folder.join("odd/adapter.safetensors"), b"not ours").unwrap();
        adapters.changes().unwrap();
        assert_eq!(adapters.changes().unwrap().0, ["odd"]);
        adapters.pass("odd").unwrap();
        assert_eq!(adapters.changes().unwrap().0, Vec::<String>::new());

        fs::remove_dir_all(folder.join("warm")).unwrap();
        assert_eq!(adapters.changes().unwrap().1, Vec::<String>::new(), "one look that misses it unlists nothing");
        assert_eq!(adapters.changes().unwrap().1, ["warm"]);
        fs::remove_dir_all(folder).unwrap();
    }
}
