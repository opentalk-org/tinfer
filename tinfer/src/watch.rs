//! Keeps the loaded models in line with their folders: a voice or a variant copied into a
//! model's folder, or deleted from it, is there or gone a few seconds later on every server
//! that reads the folder, with no call to any of them.

use std::collections::BTreeSet;
use std::time::Duration;

use crate::{Engine, Error, Result};

/// How often the folders are looked at. A new file is taken at the second look that finds it
/// unchanged.
const EVERY: Duration = Duration::from_secs(5);

/// Looks at every serving model's folder once and logs what changed.
fn look(engine: &Engine) -> Result<()> {
    let loaded = engine.instances()?.into_iter().map(|instance| instance.config.id).collect::<BTreeSet<_>>();
    for id in loaded {
        // A model unloaded since the list was made has no serving instance.
        let models = match engine.serving(&id) {
            Ok(models) => models,
            Err(Error::Catalog(_)) => continue,
            Err(error) => return Err(error),
        };
        for model in models {
            // One model's folder that cannot be read keeps no other model from its own.
            let found = match model.rescan() {
                Ok(found) => found,
                Err(error) => {
                    tracing::error!(tts.model = id, error.message = %error, "Folder look failed");
                    continue;
                }
            };
            // A name that came or went is a voice or a variant; what was rendered with one
            // of that name before is not what it renders now.
            for name in found.added.iter().chain(&found.removed) {
                engine.uncache(&id, name)?;
            }
            if !found.added.is_empty() || !found.removed.is_empty() {
                tracing::info!(tts.model = id, tts.added = found.added.join(","), tts.removed = found.removed.join(","), "Voices changed");
            }
            if !found.refused.is_empty() {
                tracing::warn!(tts.model = id, tts.refused = found.refused.join(","), "Files passed over");
            }
        }
    }
    Ok(())
}

/// Looks at the models' folders every few seconds for as long as the process runs. The look
/// runs off the async threads, as it reads files.
pub async fn watch_folders(engine: Engine) {
    loop {
        tokio::time::sleep(EVERY).await;
        let looked = engine.clone();
        // A look that panicked is one look lost: the next one still runs.
        match tokio::task::spawn_blocking(move || look(&looked)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::error!(error.message = %error, "Folder look failed"),
            Err(panic) => tracing::error!(error.message = %panic, "Folder look failed"),
        }
    }
}
