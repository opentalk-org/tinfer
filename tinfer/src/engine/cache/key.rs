use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use serde_json::{Map, Value};

use crate::AlignmentType;
use crate::engine::registry::EntryId;
use crate::markup::{Control, Input, Source};

/// What a stream's place in the cache depends on that the stream itself does not keep. A
/// stream holds it until its first input, so only a request that arrives whole has one.
pub(crate) struct Origin {
    pub model: String,
    pub variant: Option<String>,
    /// The model's configured settings under the request's.
    pub settings: Map<String, Value>,
}

/// Everything a whole request's audio depends on: requests with equal keys are served one take.
#[derive(Debug, PartialEq)]
pub(crate) struct Key {
    /// The instance that rendered it, so that a reloaded model starts with nothing cached.
    pub entry: EntryId,
    pub model: String,
    pub variant: Option<String>,
    /// The voice the request starts with; its turns may name others.
    pub voice: String,
    pub language: String,
    pub alignment: AlignmentType,
    pub settings: Map<String, Value>,
    pub inputs: Vec<Input>,
}

impl Key {
    /// The number the admin endpoints know the entry by. Two keys may share one; an entry
    /// serves only the key it holds, so the other is rendered every time.
    pub fn id(&self) -> u64 {
        // Settings count in name order, whatever order a request gave them in.
        let settings = self.settings.iter().collect::<BTreeMap<_, _>>();
        let identity = (self.entry, &self.model, &self.variant, &self.voice, &self.language, self.alignment, settings, &self.inputs);
        let mut hasher = DefaultHasher::new();
        format!("{identity:?}").hash(&mut hasher);
        hasher.finish()
    }

    /// The text of the request without its markup.
    pub fn text(&self) -> String {
        self.inputs.iter().filter_map(|input| if let Input::Text(text) = input { Some(text.as_str()) } else { None }).collect()
    }

    /// Whether any of the request is said in `voice`.
    pub fn speaks(&self, voice: &str) -> bool {
        self.voice == voice || self.inputs.iter().any(|input| matches!(input, Input::Open(Control::Voice(Source::Name(name))) if name == voice))
    }

    /// The model the request named: `model` or `model/variant`.
    pub fn name(&self) -> String {
        self.variant.as_ref().map_or_else(|| self.model.clone(), |variant| format!("{}/{variant}", self.model))
    }

    /// Roughly the memory the key takes, which its text dominates.
    pub fn bytes(&self) -> usize {
        let inputs = self.inputs.len() * size_of::<Input>() + self.text().len();
        let settings = self.settings.iter().map(|(name, value)| name.len() + value.to_string().len()).sum::<usize>();
        size_of::<Self>() + inputs + settings
    }
}
