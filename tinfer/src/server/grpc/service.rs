use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::sync::mpsc;
use tokio_stream::Stream;
use tonic::metadata::MetadataMap;
use tonic::{Request, Response, Status, Streaming};
use tracing::Span;

use super::feed::Feeder;
use super::output::Writer;
use super::pb;
use super::pb::input_event::Event as Input;
use super::pb::output_event::Event;
use super::pump::{Control, output, pump};
use super::setup::{self, Setup};
use super::ssml::{Item, Limits, Parser};
use super::{capabilities, ssml_status, status};
use crate::metrics::METRICS;
use crate::server::health::{Admission, HealthState};
use crate::{AlignmentType, AsyncEngine, AsyncStream, GrpcSettings, StreamParams, Trace};

type Events = Pin<Box<dyn Stream<Item = Result<pb::OutputEvent, Status>> + Send>>;

pub(super) struct Speech {
    pub engine: AsyncEngine,
    pub health: Arc<HealthState>,
    pub settings: GrpcSettings,
    pub generations: AtomicU64,
}

/// The trace a caller names in its request's metadata, in the W3C form or the B3 form, or a
/// trace of the request's own; and the call it serves, when `x-call-id` names it.
fn caller(metadata: &MetadataMap) -> Trace {
    let header = |name: &str| metadata.get(name).and_then(|value| value.to_str().ok());
    let trace = header("traceparent")
        .and_then(Trace::from_traceparent)
        .or_else(|| header("x-b3-traceid").and_then(|trace| Trace::from_b3(trace, header("x-b3-spanid"))))
        .unwrap_or_else(Trace::fresh);
    Trace { call_id: header("x-call-id").map(str::to_owned), ..trace }
}

/// Logs a request that was refused before its stream opened, with the trace its lines would
/// have had: the server is busy or draining, or the request names what it does not have.
fn refused(method: &'static str, trace: &Trace) -> impl Fn(Status) -> Status + use<> {
    let (trace_id, call_id) = (trace.trace_id.clone(), trace.call_id.clone());
    move |status| {
        METRICS.refused.with_label_values(&[&format!("{:?}", status.code())]).inc();
        tracing::warn!(trace_id, call_id, rpc.system = "grpc", rpc.method = method, rpc.grpc.status_code = status.code() as i32, error.message = status.message(), "Request refused");
        status
    }
}

/// One utterance's engine stream and the halves that feed and read it.
struct Utterance {
    stream: AsyncStream,
    feeder: Feeder,
    writer: Writer,
    ready: pb::Ready,
    admission: Admission,
    span: Span,
}

#[tonic::async_trait]
impl pb::speech_service_server::SpeechService for Speech {
    async fn synthesize(&self, request: Request<pb::Request>) -> Result<Response<pb::Result>, Status> {
        let trace = caller(request.metadata());
        let request = request.into_inner();
        let text = request.ssml.clone();
        let refuse = refused("Synthesize", &trace);
        let (config, items) = self.complete(request).map_err(&refuse)?;
        let mut utterance = self.open(config, "Synthesize", trace, Some(&text)).await.map_err(&refuse)?;
        let result = collect(&mut utterance, items).await;
        let _ = utterance.stream.cancel().await;
        let _ = utterance.stream.close().await;
        let events = result.inspect_err(|status| utterance.span.in_scope(|| tracing::warn!(rpc.grpc.status_code = status.code() as i32, error.message = status.message(), "Response failed")))?;
        let mut response = pb::Result { ready: Some(utterance.ready), audio_output: None, annotations: Vec::new(), end: None };
        let mut audio = Vec::new();
        for event in events {
            match event {
                Event::Audio(bytes) => audio.extend(bytes),
                Event::Annotations(batch) => match response.annotations.iter_mut().find(|group| group.kind == batch.kind) {
                    Some(group) => group.items.extend(batch.items),
                    None => response.annotations.push(batch),
                },
                Event::End(end) => response.end = Some(end),
                Event::Flushed(_) | Event::Ready(_) | Event::Applied(_) | Event::Updated(_) | Event::Cleared(_) => {
                    unreachable!("a complete request has no commands or feature events")
                }
            }
        }
        response.audio_output = Some(pb::result::AudioOutput::Audio(audio));
        Ok(Response::new(response))
    }

    type SynthesizeStreamStream = Events;

    async fn synthesize_stream(&self, request: Request<pb::Request>) -> Result<Response<Events>, Status> {
        let trace = caller(request.metadata());
        let request = request.into_inner();
        let text = request.ssml.clone();
        let refuse = refused("SynthesizeStream", &trace);
        let (config, items) = self.complete(request).map_err(&refuse)?;
        let Utterance { stream, mut feeder, writer, ready, admission, span } = self.open(config, "SynthesizeStream", trace, Some(&text)).await.map_err(&refuse)?;
        if let Err(status) = feeder.document(items).await {
            span.in_scope(|| tracing::warn!(rpc.grpc.status_code = status.code() as i32, error.message = status.message(), "Response failed"));
            let _ = stream.cancel().await;
            let _ = stream.close().await;
            return Err(status);
        }
        let (output, events) = output(self.settings.max_output_bytes, span);
        let _ = output.send(Event::Ready(ready));
        let (_, control) = mpsc::unbounded_channel();
        tokio::spawn(pump(stream, writer, control, output, admission));
        Ok(Response::new(Box::pin(events)))
    }

    type SynthesizeIncrementalStream = Events;

    async fn synthesize_incremental(&self, request: Request<Streaming<pb::InputEvent>>) -> Result<Response<Events>, Status> {
        let trace = caller(request.metadata());
        let mut inbound = request.into_inner();
        let idle = Duration::from_millis(self.settings.idle_timeout_ms);
        let refuse = refused("SynthesizeIncremental", &trace);
        let first = tokio::time::timeout(idle, inbound.message())
            .await
            .map_err(|_| refuse(Status::deadline_exceeded("no config before the idle timeout")))?
            .map_err(&refuse)?;
        let config = match first {
            Some(pb::InputEvent { sequence: 1, event: Some(Input::Config(config)) }) => config,
            _ => return Err(refuse(Status::invalid_argument("the first input event must be config with sequence 1"))),
        };
        let Utterance { stream, feeder, writer, ready, admission, span } = self.open(config, "SynthesizeIncremental", trace, None).await.map_err(&refuse)?;
        let (output, events) = output(self.settings.max_output_bytes, span.clone());
        let _ = output.send(Event::Ready(ready));
        let (control_tx, control_rx) = mpsc::unbounded_channel();
        tokio::spawn(pump(stream, writer, control_rx, output, admission));
        let session = Session { parser: Parser::new(self.limits()), feeder, control: control_tx, idle, span };
        tokio::spawn(session.run(inbound));
        Ok(Response::new(Box::pin(events)))
    }

    async fn get_capabilities(&self, request: Request<pb::Config>) -> Result<Response<pb::Capabilities>, Status> {
        let refuse = refused("GetCapabilities", &caller(request.metadata()));
        let setup = setup::resolve(&self.engine, request.into_inner(), false).await.map_err(refuse)?;
        Ok(Response::new(capabilities::capabilities(&setup, &self.settings)))
    }
}

impl Speech {
    fn limits(&self) -> Limits {
        Limits {
            xml_bytes: self.settings.max_xml_bytes,
            incomplete_markup_bytes: self.settings.max_incomplete_markup_bytes,
            element_depth: self.settings.max_element_depth,
        }
    }

    /// A complete request is validated in full before any generation starts.
    fn complete(&self, request: pb::Request) -> Result<(pb::Config, Vec<Item>), Status> {
        let config = request.config.ok_or_else(|| Status::invalid_argument("config is required"))?;
        let mut parser = Parser::new(self.limits());
        let items = parser.push(&request.ssml).map_err(|error| ssml_status(&error))?;
        parser.check_finish().map_err(|error| ssml_status(&error))?;
        Ok((config, items))
    }

    /// Opens the stream of a request; `text` is the whole of it when it came complete.
    async fn open(&self, config: pb::Config, method: &'static str, trace: Trace, text: Option<&str>) -> Result<Utterance, Status> {
        let unary = method == "Synthesize";
        let admission = self.health.admit().ok_or_else(|| Status::unavailable("server is not accepting requests"))?;
        let setup: Arc<Setup> = Arc::new(setup::resolve(&self.engine, config, unary).await?);
        let params = StreamParams {
            alignment_type: setup.timing.map_or(AlignmentType::None, |timing| timing.alignment),
            language: Some(setup.info.default_language.clone()),
            model: serde_json::Value::Object(setup.settings.clone()),
            trace,
            ..self.engine.stream_params()
        };
        let stream = self.engine.create_stream(&setup.model, &setup.default_voice, params).await.map_err(status)?;
        let span = crate::log::of(stream.id());
        // Logged before anything is generated, with all that a repeat of the request needs.
        let output = setup.effective.output.as_ref().expect("a resolved config names its output");
        span.in_scope(|| {
            tracing::info!(
                rpc.system = "grpc",
                rpc.service = "speech.v1.SpeechService",
                rpc.method = method,
                tts.language = setup.info.default_language,
                tts.overrides = %serde_json::Value::Object(setup.settings.clone()),
                tts.output_codec = output.codec,
                tts.output_container = output.container,
                tts.output_sample_rate_hz = output.sample_rate_hz,
                tts.annotations = setup.effective.annotations.join(","),
                tts.text = text,
                "Request received"
            );
        });
        let book = Arc::default();
        let writer = Writer::new(setup.clone(), Arc::clone(&book))?;
        let ready = pb::Ready {
            effective_config: Some(setup.effective.clone()),
            applied: Vec::new(),
            generation_id: format!("tinfer-{}", self.generations.fetch_add(1, Ordering::Relaxed)),
        };
        Ok(Utterance { feeder: Feeder::new(setup, stream.clone(), book), stream, writer, ready, admission, span })
    }
}

async fn collect(utterance: &mut Utterance, items: Vec<Item>) -> Result<Vec<Event>, Status> {
    utterance.feeder.document(items).await?;
    let mut events = Vec::new();
    while !utterance.writer.event(utterance.stream.recv_event().await.map_err(status)?, &mut events)? {}
    Ok(events)
}

/// The input half of an incremental RPC.
struct Session {
    parser: Parser,
    feeder: Feeder,
    control: mpsc::UnboundedSender<Control>,
    idle: Duration,
    span: Span,
}

impl Session {
    async fn run(mut self, mut inbound: Streaming<pb::InputEvent>) {
        if let Err(error) = self.read(&mut inbound).await {
            let _ = self.control.send(Control::Fail(error));
        }
    }

    /// Returns once the input is finished, cancelled or failed; the output side ends the RPC.
    async fn read(&mut self, inbound: &mut Streaming<pb::InputEvent>) -> Result<(), Status> {
        let mut sequence = 1;
        let mut finished = false;
        loop {
            let message = match finished {
                true => inbound.message().await?,
                false => match tokio::time::timeout(self.idle, inbound.message()).await {
                    Ok(message) => message?,
                    // A client that went quiet has said all it will: what it sent is still
                    // spoken to its end. Its document may be open yet, which a finish of its
                    // own would be refused for.
                    Err(_) => {
                        self.span.in_scope(|| tracing::warn!("Input finished by the idle timeout"));
                        self.feeder.finish().await?;
                        finished = true;
                        continue;
                    }
                },
            };
            let Some(pb::InputEvent { sequence: received, event }) = message else {
                if !finished {
                    self.finish().await?;
                }
                return Ok(());
            };
            sequence += 1;
            if received != sequence {
                return Err(Status::invalid_argument(format!("input sequence {received} does not follow {}", sequence - 1)));
            }
            match (event, finished) {
                (Some(Input::Cancel(_)), _) => {
                    let _ = self.control.send(Control::Cancel);
                    return Ok(());
                }
                (Some(Input::SsmlChunk(chunk)), false) => {
                    self.span.in_scope(|| tracing::info!(tts.text = chunk, "Text received"));
                    let items = self.parser.push(&chunk).map_err(|error| ssml_status(&error))?;
                    self.feeder.items(items).await?;
                }
                (Some(Input::Flush(_)), false) => {
                    self.parser.check_flush().map_err(|error| ssml_status(&error))?;
                    self.feeder.flush(sequence).await?;
                }
                (Some(Input::Finish(_)), false) => {
                    self.finish().await?;
                    finished = true;
                }
                (Some(Input::Update(_) | Input::ClearPending(_)), false) => {
                    return Err(Status::unimplemented("update and clear_pending are not supported"));
                }
                (Some(Input::Config(_)), _) => return Err(Status::invalid_argument("config may only be sent first")),
                (None, _) => return Err(Status::invalid_argument("input event is empty")),
                (Some(_), true) => return Err(Status::invalid_argument("only cancel may follow finish or the idle timeout")),
            }
        }
    }

    async fn finish(&mut self) -> Result<(), Status> {
        self.parser.check_finish().map_err(|error| ssml_status(&error))?;
        self.feeder.finish().await
    }
}
