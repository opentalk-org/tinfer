use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    pub architecture_id: String,
    pub sample_rate: u32,
    pub default_language: String,
    pub supported_languages: Vec<String>,
}

impl Manifest {
    pub fn load(root: &Path) -> Result<Self> {
        let source = fs::read_to_string(root.join("model.toml")).map_err(|error| Error::Validation(error.to_string()))?;
        let manifest: Self =
            toml::from_str(&source).map_err(|error| Error::Validation(format!("invalid codeclm manifest: {error}")))?;
        if manifest.architecture_id != "codeclm-v1"
            || manifest.sample_rate != 24_000
            || !manifest.supported_languages.contains(&manifest.default_language)
        {
            return Err(Error::Validation("invalid codeclm manifest invariants".into()));
        }
        Ok(manifest)
    }
}
