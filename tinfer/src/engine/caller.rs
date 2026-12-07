use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Sender, bounded};

use super::engine::Message;
use super::registry::EntryId;
use crate::models::{Model, StepInput};

/// One step for one model entry; outputs return in `inputs` order.
pub(crate) struct Call {
    pub entry: EntryId,
    pub model: Arc<dyn Model>,
    pub inputs: Vec<StepInput>,
}

/// Starts the step loop of one model instance. It ends once the returned sender is dropped.
pub(crate) fn spawn(tx: Sender<Message>) -> (Sender<Call>, JoinHandle<()>) {
    let (work, rx) = bounded::<Call>(1);
    let join = std::thread::spawn(move || {
        while let Ok(call) = rx.recv() {
            let result = call.model.step(&call.inputs);
            if tx.send(Message::Complete(call, result)).is_err() {
                break;
            }
        }
    });
    (work, join)
}
