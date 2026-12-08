use std::sync::Arc;

use crate::{Error, ModelConfig, Result};

pub mod base;
mod stub;
#[cfg(feature = "cuda")]
mod styletts2;

pub use base::{Controls, Model, Progress, Scope, SessionSpec, StepInput, StepOutput, TextInput, Token, TokenizeInput, Unit};

pub fn load(config: &ModelConfig) -> Result<Arc<dyn Model>> {
    match config.model.as_str() {
        "stub" => stub::load(config, TextInput::Sentences),
        "stub-incremental" => stub::load(config, TextInput::Incremental),
        #[cfg(feature = "cuda")]
        "styletts2" => styletts2::load(config),
        #[cfg(not(feature = "cuda"))]
        "styletts2" => Err(Error::Validation("StyleTTS2 needs tinfer built with the cuda feature".into())),
        model => Err(Error::Catalog(format!("unknown model implementation: {model}"))),
    }
}
