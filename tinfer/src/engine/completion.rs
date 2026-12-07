use std::time::Duration;

use super::caller::{Call, Dispatch};
use super::engine::Delivery;
use super::registry::Registry;
use super::scheduler::Request;
use crate::{Error, ModelOutput, Result};

pub(crate) fn complete(registry: &mut Registry, requests: &mut [Request], call: Call, result: Result<Vec<ModelOutput>>) {
    registry.release(call.entry);
    let outputs = match result {
        Ok(outputs) if outputs.len() == call.dispatches.len() => outputs,
        Ok(_) => return fail(requests, &call, Error::Inference("model output count differs from batch".into())),
        Err(error) => return fail(requests, &call, error),
    };
    for (dispatch, output) in call.dispatches.iter().zip(outputs) {
        let Some(request) = current(requests, dispatch) else {
            discard(&call, dispatch);
            continue;
        };
        request.pending -= 1;
        request.state = output.state;
        if !output.audio.is_empty() {
            request.collected_time += Duration::from_secs_f64(output.audio.len() as f64 / output.sample_rate as f64);
            let _ = request.output.send(Delivery::Chunk(crate::AudioChunk {
                audio: output.audio,
                sample_rate: output.sample_rate,
                chunk_index: dispatch.chunk_index,
                text_span: dispatch.text_span.clone(),
                alignment: output.alignment,
            }));
            request.output_index += 1;
        }
        if output.complete {
            request.active = None;
        }
        if output.complete && request.pending == 0 && request.drained() {
            let _ = request.output.send(Delivery::End(request.finished));
        }
    }
}

fn fail(requests: &mut [Request], call: &Call, error: Error) {
    for dispatch in &call.dispatches {
        let Some(request) = current(requests, dispatch) else {
            discard(call, dispatch);
            continue;
        };
        request.pending -= 1;
        request.collected_time = Duration::ZERO;
        request.start_time = None;
        request.active = None;
        let _ = call.model.close_stream(request.id);
        let _ = request.output.send(Delivery::Error(error.clone()));
    }
}

fn current<'a>(requests: &'a mut [Request], dispatch: &Dispatch) -> Option<&'a mut Request> {
    requests.iter_mut().find(|request| request.id == dispatch.request_id && request.nonce == dispatch.nonce)
}

/// The stream was cancelled or closed while this call ran, and the model stored
/// state for it on return; nothing else will ever release that state.
fn discard(call: &Call, dispatch: &Dispatch) {
    let _ = call.model.close_stream(dispatch.request_id);
}
