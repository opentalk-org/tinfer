//! Keeps the loaded models in line with their folders: a voice or a variant copied into a
//! model's folder, or deleted from it, is there or gone a few seconds later on every server
//! that reads the folder, with no call to any of them.

use std::collections::BTreeSet;
use std::time::Duration;

use crate::{Engine, Result};

/// How often the folders are looked at. A new file is taken at the second look that finds it
/// unchanged.
const EVERY: Duration = Duration::from_secs(5);

/// Looks at every serving model's folder once and logs what changed.
fn look(engine: &Engine) -> Result<()> {
    let loaded = engine.instances()?.into_iter().map(|instance| instance.config.id).collect::<BTreeSet<_>>();
    for id in loaded {
        for model in engine.serving(&id)? {
            let found = model.rescan()?;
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
        match tokio::task::spawn_blocking(move || look(&looked)).await.expect("the folder look does not panic") {
            Ok(()) => {}
            Err(error) => tracing::error!(error.message = %error, "Folder look failed"),
        }
    }
}
