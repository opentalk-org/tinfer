use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use crossbeam_channel::{Sender, bounded, unbounded};

use super::engine::Message;
use super::registry::EntryId;
use crate::{Error, Result};
use crate::models::{Cue, Model, Scope, Styling, StepInput, Token, TokenizeInput};

/// One step for one model entry; outputs return in `inputs` order.
pub(crate) struct Call {
    pub entry: EntryId,
    pub model: Arc<dyn Model>,
    pub inputs: Vec<StepInput>,
}

/// One stream's committed chunks to tokenize, in order.
pub(crate) struct TokenizeJob {
    pub stream: u64,
    pub scope: Scope,
    pub texts: Vec<String>,
    /// For each text, the styles open at its start and what the markup asks for inside it.
    pub marks: Vec<(Vec<Styling>, Vec<Cue>)>,
}

/// A job's tokens, one result per chunk.
pub(crate) struct Tokenized {
    pub stream: u64,
    pub tokens: Vec<Result<Vec<Token>>>,
}

/// Tokenizer threads per entry. A stream has one job in flight at a time, so its chunks stay in
/// order across threads. One suffices: it batches whatever queued meanwhile, and the model
/// spreads a batch over the CPU itself, so more threads only contend for it.
const TOKENIZERS: usize = 1;

/// An entry's worker threads: the step loop, one call at a time, and the tokenizers, which
/// convert text beside the steps so the coordinator and the GPU never wait on it.
pub(crate) struct Workers {
    pub step: Sender<Call>,
    pub tokenize: Sender<TokenizeJob>,
    threads: Vec<JoinHandle<()>>,
    /// A step of the model panicked: what it left half done is unknown, so the instance
    /// counts as unhealthy from then on.
    panicked: Arc<AtomicBool>,
}

impl Workers {
    /// Starts both loops of one model instance; they end once the workers are dropped or joined.
    pub fn spawn(model: Arc<dyn Model>, tx: Sender<Message>) -> Self {
        let (step, steps) = bounded::<Call>(1);
        let results = tx.clone();
        let panicked = Arc::new(AtomicBool::new(false));
        let stepped = panicked.clone();
        let stepper = std::thread::spawn(move || {
            while let Ok(call) = steps.recv() {
                // A panic that ended this thread would leave the call's streams waiting forever.
                let result = catch_unwind(AssertUnwindSafe(|| call.model.step(&call.inputs))).unwrap_or_else(|_| {
                    stepped.store(true, Ordering::Relaxed);
                    Err(Error::Inference("the model's step panicked".into()))
                });
                if results.send(Message::Complete(call, result)).is_err() {
                    break;
                }
            }
        });
        let (tokenize, jobs) = unbounded::<TokenizeJob>();
        let tokenizers = (0..TOKENIZERS).map(|_| {
            let (jobs, tx, model) = (jobs.clone(), tx.clone(), model.clone());
            std::thread::spawn(move || {
                // Everything queued meanwhile goes in one call, which the model batches.
                while let Ok(first) = jobs.recv() {
                    let batch = std::iter::once(first).chain(jobs.try_iter()).collect::<Vec<_>>();
                    // A text the tokenizer panics on fails the streams of its batch and no
                    // others: the instance keeps serving, where a restart would cut every call.
                    let tokenized = catch_unwind(AssertUnwindSafe(|| tokenize_batch(model.as_ref(), &batch))).unwrap_or_else(|_| {
                        let failed = |job: &TokenizeJob| job.texts.iter().map(|_| Err(Error::Inference("the model's tokenizer panicked".into()))).collect();
                        batch.iter().map(|job| Tokenized { stream: job.stream, tokens: failed(job) }).collect()
                    });
                    if tx.send(Message::Tokens(tokenized)).is_err() {
                        break;
                    }
                }
            })
        });
        let threads = std::iter::once(stepper).chain(tokenizers).collect();
        Self { step, tokenize, threads, panicked }
    }

    pub fn health(&self) -> Result<()> {
        if self.panicked.load(Ordering::Relaxed) {
            return Err(Error::Inference("a step of the model panicked".into()));
        }
        Ok(())
    }

    /// Closes both queues and waits for the loops to finish their current work.
    pub fn join(self) {
        let Self { step, tokenize, threads, .. } = self;
        drop((step, tokenize));
        for thread in threads {
            thread.join().expect("model worker threads must not panic");
        }
    }
}

fn tokenize_batch(model: &dyn Model, batch: &[TokenizeJob]) -> Vec<Tokenized> {
    let inputs = batch
        .iter()
        .flat_map(|job| job.texts.iter().zip(&job.marks).map(|(text, (styles, cues))| TokenizeInput { stream: job.stream, text, scope: &job.scope, styles, cues }))
        .collect::<Vec<_>>();
    let mut results = model.tokenize(&inputs).into_iter();
    assert_eq!(results.len(), inputs.len(), "the model tokenizes every input");
    batch.iter().map(|job| Tokenized { stream: job.stream, tokens: results.by_ref().take(job.texts.len()).collect() }).collect()
}
