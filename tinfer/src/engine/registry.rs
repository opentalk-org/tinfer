use std::collections::HashSet;
use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::Sender;

use super::caller::Call;

use crate::models::Model;
use crate::{Error, ModelConfig, ModelInfo, Result};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct EntryId(pub u64);

/// One loaded model instance. Several entries may serve the same model id, e.g. while a
/// reloaded instance replaces a draining one.
pub(crate) struct Loaded {
    pub id: EntryId,
    pub model: Arc<dyn Model>,
    pub config: ModelConfig,
    pub settings: serde_json::Map<String, serde_json::Value>,
    pub busy: bool,
    /// The instance's own step loop; one call at a time, guarded by `busy`.
    pub work: Sender<Call>,
    pub caller: JoinHandle<()>,
    /// Accepts no new streams; removed once its streams end or its drain deadline passes.
    pub draining: bool,
}

pub(crate) struct Registry {
    pub entries: Vec<Loaded>,
    next_id: u64,
}

impl Default for Registry {
    fn default() -> Self {
        Self { entries: Vec::new(), next_id: 1 }
    }
}

impl Registry {
    pub fn add(&mut self, model: Arc<dyn Model>, config: ModelConfig, work: Sender<Call>, caller: JoinHandle<()>) -> EntryId {
        let id = EntryId(self.next_id);
        self.next_id += 1;
        let settings = config.settings.as_object().expect("validated model settings are an object").clone();
        self.entries.push(Loaded { id, model, config, settings, busy: false, work, caller, draining: false });
        id
    }

    pub fn serving(&self, model: &str) -> bool {
        self.active().any(|entry| entry.model.info().model_id == model)
    }

    /// Marks every serving entry of `model` except `keep` as draining and returns them.
    pub fn drain(&mut self, model: &str, keep: Option<EntryId>) -> Vec<EntryId> {
        self.entries
            .iter_mut()
            .filter(|entry| !entry.draining && entry.model.info().model_id == model && Some(entry.id) != keep)
            .map(|entry| {
                entry.draining = true;
                entry.id
            })
            .collect()
    }

    /// Dropping an entry closes its work channel, so its step loop ends after any in-flight step.
    pub fn remove(&mut self, ids: &[EntryId]) {
        self.entries.retain(|entry| !ids.contains(&entry.id));
    }

    /// Ends every step loop and waits for them; used at shutdown.
    pub fn shutdown(self) {
        for entry in self.entries {
            drop(entry.work);
            entry.caller.join().expect("caller thread must not panic");
        }
    }

    fn active(&self) -> impl Iterator<Item = &Loaded> {
        self.entries.iter().filter(|entry| !entry.draining)
    }

    /// Picks the entry of `model` with the fewest streams, as counted by `load`.
    pub fn assign(&self, model: &str, load: impl Fn(EntryId) -> usize) -> Result<&Loaded> {
        self.active()
            .filter(|entry| entry.model.info().model_id == model)
            .min_by_key(|entry| load(entry.id))
            .ok_or_else(|| Error::Catalog(format!("model not found: {model}")))
    }

    pub fn entry(&self, id: EntryId) -> &Loaded {
        self.entries.iter().find(|entry| entry.id == id).expect("streams reference loaded entries")
    }

    /// Marks an idle entry busy and returns its model, or `None` while a step runs on it.
    pub fn acquire(&mut self, id: EntryId) -> Option<Arc<dyn Model>> {
        let entry = self.entries.iter_mut().find(|entry| entry.id == id).expect("streams reference loaded entries");
        (!entry.busy).then(|| {
            entry.busy = true;
            entry.model.clone()
        })
    }

    /// The entry may be gone when its model was unloaded during the step.
    pub fn release(&mut self, id: EntryId) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) {
            entry.busy = false;
        }
    }

    pub fn infos(&self) -> Vec<ModelInfo> {
        let mut seen = HashSet::new();
        self.active()
            .filter_map(|entry| {
                let info = entry.model.info();
                seen.insert(info.model_id.clone()).then(|| info.clone())
            })
            .collect()
    }

    pub fn voices(&self, model: &str) -> Result<Vec<String>> {
        self.active()
            .find(|entry| entry.model.info().model_id == model)
            .map(|entry| entry.model.voices().to_vec())
            .ok_or_else(|| Error::Catalog(format!("model not found: {model}")))
    }
}
