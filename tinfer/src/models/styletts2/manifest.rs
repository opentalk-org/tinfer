use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::{Error, Result};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    pub architecture_id: String,
    pub sample_rate: u32,
    pub default_language: String,
    pub supported_languages: Vec<String>,
    pub symbols: Vec<String>,
    #[serde(skip)]
    pub voices: BTreeMap<String, PathBuf>,
}

impl Manifest {
    pub fn load(root: &Path) -> Result<Self> {
        let source = fs::read_to_string(root.join("model.toml")).map_err(|error| Error::Validation(error.to_string()))?;
        let mut manifest: Self =
            toml::from_str(&source).map_err(|error| Error::Validation(format!("invalid StyleTTS2 manifest: {error}")))?;
        let unique_languages = manifest.supported_languages.iter().collect::<HashSet<_>>();
        if manifest.architecture_id.is_empty()
            || manifest.sample_rate != 24_000
            || manifest.supported_languages.is_empty()
            || unique_languages.len() != manifest.supported_languages.len()
            || !manifest.supported_languages.contains(&manifest.default_language)
            || manifest.symbols.first().map(String::as_str) != Some("$")
            || manifest.symbols.iter().any(String::is_empty)
            || manifest.symbols.iter().any(|symbol| symbol.chars().count() != 1)
        {
            return Err(Error::Validation("invalid StyleTTS2 manifest invariants".into()));
        }
        manifest.voices = fs::read_dir(root.join("voices"))
            .map_err(|error| Error::Validation(error.to_string()))?
            .map(|entry| entry.map_err(|error| Error::Validation(error.to_string())))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .filter(|entry| entry.path().extension().and_then(|extension| extension.to_str()) == Some("tinf"))
            .map(|entry| {
                let path = entry.path();
                let id = path.file_stem().expect("voice path has a stem").to_string_lossy().into_owned();
                (id, path)
            })
            .collect();
        if manifest.voices.is_empty() {
            return Err(Error::Validation("StyleTTS2 export contains no voices".into()));
        }
        Ok(manifest)
    }
}
