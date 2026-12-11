use super::caller::Call;
use super::engine::Delivery;
use super::registry::Registry;
use super::request::Request;
use super::scheduler::close_session;
use crate::models::{Progress, StepOutput};
use crate::{Error, Result};

pub(crate) fn complete(registry: &mut Registry, requests: &mut [Request], call: Call, result: Result<Vec<Result<StepOutput>>>) {
    registry.release(call.entry);
    let outputs = match result {
        Ok(outputs) if outputs.len() == call.inputs.len() => outputs,
        Ok(_) => return fail(requests, &call, Error::Inference("model output count differs from batch".into())),
        Err(error) => return fail(requests, &call, error),
    };
    for (input, output) in call.inputs.iter().zip(outputs) {
        let Some(request) = settle(requests, &call, input.stream) else { continue };
        if let Err(error) = output.and_then(|output| apply(request, output)) {
            request.cancelled = true;
            close_session(request, call.model.as_ref());
            let _ = request.output.send(Delivery::Error(error));
        }
    }
}

/// Ends the stream's step and returns it when its output still matters. A stream closed or
/// cancelled during the step gets its deferred session close here instead.
fn settle<'a>(requests: &'a mut [Request], call: &Call, stream: u64) -> Option<&'a mut Request> {
    let Some(request) = requests.iter_mut().find(|request| request.id == stream) else {
        let _ = call.model.close(stream);
        return None;
    };
    request.in_flight = false;
    if request.cancelled {
        close_session(request, call.model.as_ref());
        return None;
    }
    Some(request)
}

fn apply(request: &mut Request, output: StepOutput) -> Result<()> {
    if !output.audio.is_empty() {
        let (source, gain) = request
            .rendering
            .iter()
            .find(|rendering| rendering.id == output.unit)
            .map(|rendering| (rendering.source.clone(), rendering.gain as f32))
            .ok_or_else(|| Error::Inference(format!("model rendered unknown unit {}", output.unit)))?;
        let alignment = output.alignment.map(|mut alignment| {
            for item in &mut alignment.items {
                item.span = item.span.start + source.start..item.span.end + source.start;
            }
            alignment
        });
        let audio = output.audio.into_iter().map(|sample| sample * gain).collect();
        request.emit_audio(audio, source, alignment);
    }
    match output.progress {
        Progress::Rendering => {}
        Progress::NeedsInput if request.sent_end => return Err(Error::Inference("model needs input after the input ended".into())),
        Progress::NeedsInput => request.waiting = true,
        Progress::Finished => {
            if request.rendering.front().map(|rendering| rendering.id) != Some(output.unit) {
                return Err(Error::Inference(format!("model finished unit {} out of order", output.unit)));
            }
            request.rendering.pop_front();
            if request.idle() {
                let _ = request.output.send(Delivery::End(request.finished));
            }
        }
    }
    Ok(())
}

/// A failed step ends every stream in it: their model sessions may hold partial state.
fn fail(requests: &mut [Request], call: &Call, error: Error) {
    for input in &call.inputs {
        let Some(request) = settle(requests, call, input.stream) else { continue };
        request.cancelled = true;
        close_session(request, call.model.as_ref());
        let _ = request.output.send(Delivery::Error(error.clone()));
    }
}
