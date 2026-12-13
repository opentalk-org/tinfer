use std::sync::Arc;
use std::time::Duration;

use super::engine::StreamEvent;
use crate::markup::Input;
use crate::{AudioChunk, CacheFilter, CacheStatus, Engine, Error, InstanceInfo, InstanceState, ModelConfig, ModelInfo, Recording, Result, Stream, StreamParams};

#[derive(Clone)]
pub struct AsyncEngine {
    engine: Engine,
}

#[derive(Clone)]
pub struct AsyncStream {
    stream: Arc<Stream>,
}

impl AsyncEngine {
    pub fn new(engine: Engine) -> Self {
        Self { engine }
    }

    pub async fn load_model(&self, config: ModelConfig) -> Result<()> {
        self.call(move |engine| engine.load_model(config)).await
    }

    pub async fn reload_model(&self, config: ModelConfig, drain: Duration) -> Result<()> {
        self.call(move |engine| engine.reload_model(config, drain)).await
    }

    pub async fn unload_model(&self, model: &str, drain: Duration) -> Result<()> {
        let model = model.to_owned();
        self.call(move |engine| engine.unload_model(&model, drain)).await
    }

    pub async fn instances(&self) -> Result<Vec<InstanceInfo>> {
        self.call(|engine| engine.instances()).await
    }

    pub async fn get_model_ids(&self) -> Result<Vec<String>> {
        self.call(|engine| engine.get_model_ids()).await
    }

    pub async fn get_model_infos(&self) -> Result<Vec<ModelInfo>> {
        self.call(|engine| engine.get_model_infos()).await
    }

    pub async fn health(&self) -> Result<()> {
        self.call(|engine| engine.health()).await
    }

    /// Whether a request can be served: what is loaded can render, and a model is loaded that
    /// takes streams. A server with none is alive but not to be sent traffic.
    pub async fn ready(&self) -> Result<()> {
        self.health().await?;
        if !self.instances().await?.iter().any(|instance| instance.state == InstanceState::Ready) {
            return Err(Error::Catalog("no model is loaded".into()));
        }
        Ok(())
    }

    pub async fn get_voice_ids(&self, model: &str) -> Result<Vec<String>> {
        let model = model.to_owned();
        self.call(move |engine| engine.get_voice_ids(&model)).await
    }

    /// Makes a voice from a recording on every serving instance of the model.
    pub async fn add_voice(&self, model: &str, voice: &str, recording: Recording) -> Result<()> {
        let (model, voice) = (model.to_owned(), voice.to_owned());
        self.call(move |engine| {
            engine.serving(&model)?.iter().try_for_each(|instance| instance.add_voice(&voice, &recording))?;
            engine.uncache(&model, &voice)
        })
        .await
    }

    pub async fn remove_voice(&self, model: &str, voice: &str) -> Result<()> {
        let (model, voice) = (model.to_owned(), voice.to_owned());
        self.call(move |engine| {
            engine.serving(&model)?.iter().try_for_each(|instance| instance.remove_voice(&voice))?;
            engine.uncache(&model, &voice)
        })
        .await
    }

    pub async fn variants(&self, model: &str) -> Result<Vec<String>> {
        let model = model.to_owned();
        // Every serving instance reads the one folder, and a model that is found has one.
        self.call(move |engine| Ok(engine.serving(&model)?[0].variants())).await
    }

    /// Takes a variant of the model from its file as it was uploaded.
    pub async fn add_variant(&self, model: &str, variant: &str, weights: Vec<u8>) -> Result<()> {
        let (model, variant) = (model.to_owned(), variant.to_owned());
        self.call(move |engine| {
            engine.serving(&model)?.iter().try_for_each(|instance| instance.add_variant(&variant, &weights))?;
            engine.uncache(&model, &variant)
        })
        .await
    }

    pub async fn remove_variant(&self, model: &str, variant: &str) -> Result<()> {
        let (model, variant) = (model.to_owned(), variant.to_owned());
        self.call(move |engine| {
            engine.serving(&model)?.iter().try_for_each(|instance| instance.remove_variant(&variant))?;
            engine.uncache(&model, &variant)
        })
        .await
    }

    pub async fn cache(&self) -> Result<CacheStatus> {
        self.call(|engine| engine.cache()).await
    }

    pub async fn remove_cached(&self, id: u64) -> Result<()> {
        self.call(move |engine| engine.remove_cached(id)).await
    }

    pub async fn purge_cache(&self, filter: CacheFilter) -> Result<usize> {
        self.call(move |engine| engine.purge_cache(filter)).await
    }

    pub fn stream_params(&self) -> StreamParams {
        self.engine.stream_params()
    }

    pub async fn create_stream(&self, model: &str, voice: &str, params: StreamParams) -> Result<AsyncStream> {
        let model = model.to_owned();
        let voice = voice.to_owned();
        self.call(move |engine| engine.create_stream(&model, &voice, params)).await.map(|stream| AsyncStream { stream: Arc::new(stream) })
    }

    pub async fn start_stream(&self, model: &str, voice: &str, text: &str, params: StreamParams) -> Result<AsyncStream> {
        let (model, voice, text) = (model.to_owned(), voice.to_owned(), text.to_owned());
        self.call(move |engine| engine.start_stream(&model, &voice, &text, params))
            .await
            .map(|stream| AsyncStream { stream: Arc::new(stream) })
    }

    pub async fn generate_full(&self, model: &str, voice: &str, text: &str, params: StreamParams) -> Result<AudioChunk> {
        let (model, voice, text) = (model.to_owned(), voice.to_owned(), text.to_owned());
        self.call(move |engine| engine.generate_full(&model, &voice, &text, params)).await
    }

    pub async fn stop(&self) -> Result<()> {
        self.call(|engine| engine.stop()).await
    }

    async fn call<T: Send + 'static>(&self, call: impl FnOnce(Engine) -> Result<T> + Send + 'static) -> Result<T> {
        let engine = self.engine.clone();
        blocking(move || call(engine)).await
    }
}

impl AsyncStream {
    pub async fn add_text(&self, text: &str) -> Result<()> {
        let text = text.to_owned();
        self.call(move |stream| stream.add_text(&text)).await
    }

    pub fn id(&self) -> u64 {
        self.stream.id()
    }

    pub async fn push(&self, inputs: Vec<Input>) -> Result<()> {
        self.call(move |stream| stream.push(inputs)).await
    }

    pub async fn flush(&self, sequence: u64) -> Result<()> {
        self.call(move |stream| stream.flush(sequence)).await
    }

    /// Forwards events from one blocking reader until the stream ends or fails. Unlike
    /// `recv_event`, waiting on the receiver can be abandoned without losing an event.
    pub fn events(&self) -> tokio::sync::mpsc::UnboundedReceiver<Result<StreamEvent>> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = self.stream.clone();
        tokio::task::spawn_blocking(move || {
            loop {
                let event = stream.recv_event();
                let last = matches!(event, Err(_) | Ok(StreamEvent::End { finished: true }));
                if tx.send(event).is_err() || last {
                    break;
                }
            }
        });
        rx
    }

    pub async fn recv_event(&self) -> Result<StreamEvent> {
        self.call(|stream| stream.recv_event()).await
    }

    pub async fn force_generate(&self) -> Result<()> {
        self.call(|stream| stream.force_generate()).await
    }

    pub async fn try_generate(&self) -> Result<()> {
        self.call(|stream| stream.try_generate()).await
    }

    pub async fn finish(&self) -> Result<()> {
        self.call(|stream| stream.finish()).await
    }

    pub async fn complete(&self, inputs: Vec<Input>) -> Result<()> {
        self.call(move |stream| stream.complete(inputs)).await
    }

    pub async fn cancel(&self) -> Result<()> {
        self.call(|stream| stream.cancel()).await
    }

    pub async fn recv(&self) -> Result<Option<AudioChunk>> {
        self.call(|stream| stream.recv()).await
    }

    pub(crate) async fn recv_marked(&self) -> Result<(Option<AudioChunk>, bool)> {
        self.call(|stream| stream.recv_marked()).await
    }

    pub async fn close(&self) -> Result<()> {
        self.call(|stream| stream.close()).await
    }

    async fn call<T: Send + 'static>(&self, call: impl FnOnce(Arc<Stream>) -> Result<T> + Send + 'static) -> Result<T> {
        let stream = self.stream.clone();
        blocking(move || call(stream)).await
    }
}

async fn blocking<T: Send + 'static>(call: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(call).await.map_err(|error| crate::Error::Inference(error.to_string()))?
}
