use super::capture::Capture;
use super::key::Key;
use super::store::{Cache, Found};
use crate::Result;
use crate::engine::request::Request;
use crate::markup::Input;

/// Gives a stream its last inputs and the end of its input. A stream that had none before
/// has its whole request here: it is answered from the cache when the request is there, and
/// kept for it when the request was asked for before.
pub(crate) fn last(cache: &mut Option<Cache>, request: &mut Request, inputs: Vec<Input>) -> Result<()> {
    let (Some(cache), Some(origin)) = (cache.as_mut(), request.origin.take()) else {
        return request.push(inputs).map(|()| request.finish());
    };
    let key = Key {
        entry: request.entry,
        model: origin.model,
        variant: origin.variant,
        voice: request.scope.voice.clone(),
        language: request.scope.language.clone(),
        alignment: request.params.alignment_type,
        settings: origin.settings,
        inputs,
    };
    match cache.find(&key) {
        Found::Hit(deliveries) => {
            crate::log::of(request.id).in_scope(|| tracing::info!(tts.cache_entry = format!("{:016x}", key.id()), "Served from cache"));
            request.output.cached = true;
            request.output.heard(key.text().len());
            for delivery in deliveries {
                let _ = request.output.send(delivery);
            }
            request.finished = true;
            request.cancelled = true;
        }
        Found::Repeat => {
            request.push(key.inputs.clone())?;
            request.output.capture = Some(Capture::new(key, cache.epoch));
            request.finish();
        }
        Found::First => {
            request.push(key.inputs)?;
            request.finish();
        }
    }
    Ok(())
}

/// Makes an entry of a closing stream's audio when all of it was captured.
pub(crate) fn keep(cache: &mut Option<Cache>, request: &mut Request) {
    if let (Some(cache), Some(capture)) = (cache.as_mut(), request.output.capture.take())
        && capture.whole
    {
        cache.insert(capture);
    }
}
