use std::collections::BTreeMap;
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
    #[serde(skip)]
    pub voices: BTreeMap<String, PathBuf>,
}

impl Manifest {
    pub fn load(root: &Path) -> Result<Self> {
        let source = fs::read_to_string(root.join("model.toml")).map_err(|error| Error::Validation(error.to_string()))?;
        let mut manifest: Self =
            toml::from_str(&source).map_err(|error| Error::Validation(format!("invalid codeclm manifest: {error}")))?;
        if manifest.architecture_id != "codeclm-v1"
            || manifest.sample_rate != 24_000
            || !manifest.supported_languages.contains(&manifest.default_language)
        {
            return Err(Error::Validation("invalid codeclm manifest invariants".into()));
        }
        for entry in fs::read_dir(root.join("voices")).map_err(|error| Error::Validation(error.to_string()))? {
            let path = entry.map_err(|error| Error::Validation(error.to_string()))?.path();
            if path.extension().and_then(|extension| extension.to_str()) == Some("tinf") {
                let id = path.file_stem().expect("voice path has a stem").to_string_lossy().into_owned();
                manifest.voices.insert(id, path);
            }
        }
        if manifest.voices.is_empty() {
            return Err(Error::Validation("codeclm export contains no voices".into()));
        }
        Ok(manifest)
    }
}
