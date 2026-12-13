use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender, bounded};

use super::cache::{Cache, Query};
use super::caller::{Call, Tokenized};
use super::lifecycle::{Instance, InstanceInfo};
use crate::markup::Input;
use crate::models::Model;
use crate::models::StepOutput;
use crate::{AudioChunk, Config, Error, ModelConfig, ModelInfo, Result, StreamParams};

pub(crate) enum Delivery {
    Chunk(AudioChunk),
    Mark { name: String, at_us: u64 },
    Break { at_us: u64, duration: Duration },
    Flushed(u64),
    End(bool),
    Error(Error),
}

/// What a stream produces, in timeline order.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    Audio(AudioChunk),
    /// A mark reached on the utterance clock.
    Mark {
        name: String,
        at_us: u64,
    },
    /// A pause starts; its silence follows as audio.
    Break {
        at_us: u64,
        duration: Duration,
    },
    /// Everything before the flush with this sequence number is delivered.
    Flushed(u64),
    /// All input so far is rendered; `finished` when the stream accepts no more.
    End {
        finished: bool,
    },
}

pub(crate) enum Message {
    Add(Instance, Sender<Result<()>>),
    Replace(Instance, Duration, Sender<Result<()>>),
    Unload(String, Duration, Sender<Result<()>>),
    Instances(Sender<Result<Vec<InstanceInfo>>>),
    Models(Sender<Result<Vec<ModelInfo>>>),
    Health(Sender<Result<()>>),
    Voices(String, Sender<Result<Vec<String>>>),
    /// The serving instances of a model, for work on them that must not hold up the streams.
    Serving(String, Sender<Result<Vec<Arc<dyn Model>>>>),
    Create(String, String, StreamParams, Option<String>, Sender<Result<(u64, Receiver<Delivery>)>>),
    Push(u64, Vec<Input>, Sender<Result<()>>),
    Flush(u64, u64, Sender<Result<()>>),
    Wake(u64, Sender<Result<()>>),
    Force(u64, Sender<Result<()>>),
    Finish(u64, Sender<Result<()>>),
    /// The last inputs of a stream and the end of its input, as one step.
    Last(u64, Vec<Input>, Sender<Result<()>>),
    Cancel(u64, Sender<Result<()>>),
    Close(u64, Sender<Result<()>>),
    Complete(Call, Result<Vec<Result<StepOutput>>>),
    Tokens(Vec<Tokenized>),
    Cache(Query),
    Stop(Sender<Result<()>>),
}

#[derive(Clone)]
pub struct Engine {
    tx: Sender<Message>,
    join: Arc<Mutex<Option<JoinHandle<()>>>>,
    defaults: StreamParams,
}

pub struct Stream {
    id: u64,
    tx: Sender<Message>,
    rx: Receiver<Delivery>,
    closed: AtomicBool,
}

impl Engine {
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let instances = config.models.into_iter().map(Instance::load).collect::<Result<Vec<_>>>()?;
        let (tx, rx) = bounded(config.engine.queue_capacity);
        let batch_wait = Duration::from_millis(config.engine.engine_timeout_ms);
        let defaults = config.defaults.stream_params();
        let coordinator_tx = tx.clone();
        let cache = config.cache.enabled.then(|| Cache::new(config.cache.max_bytes));
        let join = std::thread::spawn(move || super::coordinator::coordinate(instances, rx, coordinator_tx, batch_wait, cache));
        Ok(Self { tx, join: Arc::new(Mutex::new(Some(join))), defaults })
    }

    /// Loads a model under an id that is not being served.
    pub fn load_model(&self, config: ModelConfig) -> Result<()> {
        let instance = Instance::load(config)?;
        request(&self.tx, |reply| Message::Add(instance, reply))
    }

    /// Loads a new instance of a served model, then drains the old ones; returns once they are gone.
    pub fn reload_model(&self, config: ModelConfig, drain: Duration) -> Result<()> {
        let instance = Instance::load(config)?;
        request(&self.tx, |reply| Message::Replace(instance, drain, reply))
    }

    /// Stops new streams on the model, waits up to `drain` for active ones, then removes it.
    pub fn unload_model(&self, model: &str, drain: Duration) -> Result<()> {
        request(&self.tx, |reply| Message::Unload(model.into(), drain, reply))
    }

    pub fn instances(&self) -> Result<Vec<InstanceInfo>> {
        request(&self.tx, Message::Instances)
    }

    pub fn get_model_ids(&self) -> Result<Vec<String>> {
        Ok(request(&self.tx, Message::Models)?.into_iter().map(|info| info.model_id).collect())
    }

    pub fn get_model_infos(&self) -> Result<Vec<ModelInfo>> {
        request(&self.tx, Message::Models)
    }

    /// Fails while the coordinator or a loaded model cannot render.
    pub fn health(&self) -> Result<()> {
        request(&self.tx, Message::Health)
    }

    pub fn get_voice_ids(&self, model: &str) -> Result<Vec<String>> {
        request(&self.tx, |reply| Message::Voices(model.into(), reply))
    }

    /// The serving instances of a model, for work on their voices and variants, which is
    /// done on the caller's thread so that it holds up no stream.
    pub(crate) fn serving(&self, model: &str) -> Result<Vec<Arc<dyn Model>>> {
        request(&self.tx, |reply| Message::Serving(model.into(), reply))
    }

    /// The configured defaults, with a trace of the stream's own.
    pub fn stream_params(&self) -> StreamParams {
        StreamParams { trace: crate::Trace::fresh(), ..self.defaults.clone() }
    }

    pub fn create_stream(&self, model: &str, voice: &str, params: StreamParams) -> Result<Stream> {
        let (id, rx) = request(&self.tx, |reply| Message::Create(model.into(), voice.into(), params, None, reply))?;
        Ok(Stream { id, tx: self.tx.clone(), rx, closed: AtomicBool::new(false) })
    }

    pub fn start_stream(&self, model: &str, voice: &str, text: &str, params: StreamParams) -> Result<Stream> {
        let (id, rx) = request(&self.tx, |reply| Message::Create(model.into(), voice.into(), params, Some(text.into()), reply))?;
        Ok(Stream { id, tx: self.tx.clone(), rx, closed: AtomicBool::new(false) })
    }

    pub fn generate_full(&self, model: &str, voice: &str, text: &str, params: StreamParams) -> Result<AudioChunk> {
        let stream = self.create_stream(model, voice, params)?;
        stream.add_text(text)?;
        stream.force_generate()?;
        let chunks = stream.collect_audio()?;
        stream.close()?;
        AudioChunk::merge(chunks)
    }

    /// Asks the coordinator and waits for its answer.
    pub(super) fn ask<T>(&self, message: impl FnOnce(Sender<Result<T>>) -> Message) -> Result<T> {
        request(&self.tx, message)
    }

    pub fn stop(&self) -> Result<()> {
        let Some(join) = self.join.lock().expect("engine join lock poisoned").take() else {
            return Ok(());
        };
        let result = request(&self.tx, Message::Stop);
        join.join().expect("coordinator thread must not panic");
        result
    }
}

impl Stream {
    /// The number the request log knows the stream by.
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn add_text(&self, text: &str) -> Result<()> {
        self.push(vec![Input::Text(text.into())])
    }

    /// Appends inputs, all of them or, if the stream cannot render one, none.
    pub fn push(&self, inputs: Vec<Input>) -> Result<()> {
        request(&self.tx, |reply| Message::Push(self.id, inputs, reply))
    }

    /// Renders the input so far without waiting for more and acknowledges `sequence` after
    /// its audio; later input is held until then.
    pub fn flush(&self, sequence: u64) -> Result<()> {
        request(&self.tx, |reply| Message::Flush(self.id, sequence, reply))
    }

    pub fn force_generate(&self) -> Result<()> {
        request(&self.tx, |reply| Message::Force(self.id, reply))
    }

    pub fn try_generate(&self) -> Result<()> {
        request(&self.tx, |reply| Message::Wake(self.id, reply))
    }

    pub fn finish(&self) -> Result<()> {
        request(&self.tx, |reply| Message::Finish(self.id, reply))
    }

    /// Appends the stream's last inputs and ends its input in one step. A push followed by a
    /// finish lets a model start in between on a text it must take as one that may still
    /// grow, and such a start holds back the text's last words until the finish arrives.
    pub fn complete(&self, inputs: Vec<Input>) -> Result<()> {
        request(&self.tx, |reply| Message::Last(self.id, inputs, reply))
    }

    pub fn cancel(&self) -> Result<()> {
        request(&self.tx, |reply| Message::Cancel(self.id, reply))
    }

    pub fn recv(&self) -> Result<Option<AudioChunk>> {
        self.delivery(self.rx.recv().map_err(|_| Error::Shutdown)?)
    }

    pub(crate) fn recv_marked(&self) -> Result<(Option<AudioChunk>, bool)> {
        let delivery = self.rx.recv().map_err(|_| Error::Shutdown)?;
        let final_delivery = matches!(delivery, Delivery::End(true));
        Ok((self.delivery(delivery)?, final_delivery))
    }

    pub fn get_audio(&self) -> Result<Vec<AudioChunk>> {
        self.rx.try_iter().flat_map(|delivery| self.delivery(delivery).transpose()).collect()
    }

    pub fn recv_event(&self) -> Result<StreamEvent> {
        match self.rx.recv().map_err(|_| Error::Shutdown)? {
            Delivery::Chunk(chunk) => Ok(StreamEvent::Audio(chunk)),
            Delivery::Mark { name, at_us } => Ok(StreamEvent::Mark { name, at_us }),
            Delivery::Break { at_us, duration } => Ok(StreamEvent::Break { at_us, duration }),
            Delivery::Flushed(sequence) => Ok(StreamEvent::Flushed(sequence)),
            Delivery::End(finished) => Ok(StreamEvent::End { finished }),
            Delivery::Error(error) => Err(error),
        }
    }

    /// Audio-only reading, for streams that never insert events.
    fn delivery(&self, delivery: Delivery) -> Result<Option<AudioChunk>> {
        match delivery {
            Delivery::Chunk(chunk) => Ok(Some(chunk)),
            Delivery::End(_) => Ok(None),
            Delivery::Error(error) => Err(error),
            Delivery::Mark { .. } | Delivery::Break { .. } | Delivery::Flushed(_) => {
                Err(Error::Validation("stream has timeline events; read it with recv_event".into()))
            }
        }
    }

    pub fn collect_audio(&self) -> Result<Vec<AudioChunk>> {
        std::iter::from_fn(|| self.recv().transpose()).collect()
    }

    pub fn close(&self) -> Result<()> {
        self.rx.try_iter().for_each(drop);
        self.closed.store(true, Ordering::Relaxed);
        request(&self.tx, |reply| Message::Close(self.id, reply))
    }
}

impl Drop for Stream {
    /// A stream let go of without `close`, as when the request it serves is abandoned or
    /// fails, would otherwise keep its place in the model for good.
    fn drop(&mut self) {
        if !self.closed.load(Ordering::Relaxed) {
            let (reply, _) = bounded(1);
            let _ = self.tx.send(Message::Close(self.id, reply));
        }
    }
}

fn request<T>(engine: &Sender<Message>, message: impl FnOnce(Sender<Result<T>>) -> Message) -> Result<T> {
    let (tx, rx) = bounded(1);
    engine.send(message(tx)).map_err(|_| Error::Shutdown)?;
    rx.recv().map_err(|_| Error::Shutdown)?
}
