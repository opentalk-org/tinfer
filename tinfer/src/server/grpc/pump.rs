use std::sync::Arc;
use std::time::Instant;

use prost::Message;
use tracing::Span;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio_stream::Stream;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::Status;

use super::output::Writer;
use super::pb;
use super::pb::output_event::Event;
use super::status;
use crate::AsyncStream;
use crate::server::health::Admission;

/// Requests from the input side to the output side, which owns the terminal event.
pub(super) enum Control {
    Cancel,
    Fail(Status),
}

type Queued = (Result<pb::OutputEvent, Status>, Option<OwnedSemaphorePermit>);

/// The response queue. Its bound counts encoded bytes, released as the transport takes them,
/// because a client that stops reading must fail the RPC instead of growing the queue.
pub(super) struct Output {
    tx: mpsc::UnboundedSender<Queued>,
    budget: Arc<Semaphore>,
    span: Span,
}

/// When the transport took a stream's audio, logged when the response is dropped. Beside the
/// engine's line for the stream it tells a slow client or network from a slow server.
struct Sent {
    span: Span,
    opened: Instant,
    first_audio: Option<Instant>,
    last: Instant,
    bytes: usize,
}

impl Sent {
    fn note(&mut self, event: &Result<pb::OutputEvent, Status>) {
        self.last = Instant::now();
        if let Ok(pb::OutputEvent { event: Some(Event::Audio(audio)) }) = event {
            self.first_audio.get_or_insert(self.last);
            self.bytes += audio.encoded_len();
        }
    }
}

impl Drop for Sent {
    fn drop(&mut self) {
        let _entered = self.span.enter();
        tracing::info!(
            tts.first_audio_sent_ms = self.first_audio.map(|at| at.duration_since(self.opened).as_millis() as u64),
            tts.last_sent_ms = self.last.duration_since(self.opened).as_millis() as u64,
            tts.audio_bytes = self.bytes,
            "Response sent"
        );
    }
}

/// The response queue of engine stream `stream` and the events the transport takes from it.
pub(super) fn output(max_bytes: usize, span: Span) -> (Output, impl Stream<Item = Result<pb::OutputEvent, Status>>) {
    let (tx, rx) = mpsc::unbounded_channel::<Queued>();
    let mut sent = Sent { span: span.clone(), opened: Instant::now(), first_audio: None, last: Instant::now(), bytes: 0 };
    let stream = UnboundedReceiverStream::new(rx).map(move |(event, permit)| {
        drop(permit);
        sent.note(&event);
        event
    });
    (Output { tx, budget: Arc::new(Semaphore::new(max_bytes)), span }, stream)
}

impl Output {
    /// Fails once the client is gone or the queue is over budget.
    pub fn send(&self, event: Event) -> Result<(), ()> {
        let event = pb::OutputEvent { event: Some(event) };
        let size = u32::try_from(event.encoded_len()).map_err(|_| ())?;
        let Ok(permit) = self.budget.clone().try_acquire_many_owned(size) else {
            tracing::warn!(parent: &self.span, tts.queue_free_bytes = self.budget.available_permits(), tts.event_bytes = size, "Client stopped reading");
            self.fail(Status::resource_exhausted("output queue exceeds its byte limit; the client is not reading"));
            return Err(());
        };
        self.tx.send((Ok(event), Some(permit))).map_err(drop)
    }

    pub fn fail(&self, status: Status) {
        tracing::warn!(parent: &self.span, rpc.grpc.status_code = status.code() as i32, error.message = status.message(), "Response failed");
        let _ = self.tx.send((Err(status), None));
    }
}

/// Streams one utterance's output until it ends, fails, or the input side cancels it.
/// The engine stream is released however the utterance stops.
pub(super) async fn pump(
    stream: AsyncStream,
    mut writer: Writer,
    mut control: mpsc::UnboundedReceiver<Control>,
    output: Output,
    admission: Admission,
) {
    let mut input_open = true;
    let mut events = Vec::new();
    let mut incoming = stream.events();
    loop {
        tokio::select! {
            biased;
            message = control.recv(), if input_open => match message {
                Some(Control::Cancel) => {
                    let _ = output.send(Event::End(pb::End { cancelled: true, ..Default::default() }));
                    break;
                }
                Some(Control::Fail(error)) => {
                    output.fail(error);
                    break;
                }
                None => input_open = false,
            },
            event = incoming.recv() => {
                let event = event.expect("the forwarder sends a terminal event before it stops");
                let ended = match event.map_err(status).and_then(|event| writer.event(event, &mut events)) {
                    Ok(ended) => ended,
                    Err(error) => {
                        output.fail(error);
                        break;
                    }
                };
                if events.drain(..).map(|event| output.send(event)).any(|sent| sent.is_err()) || ended {
                    break;
                }
            }
        }
    }
    let _ = stream.cancel().await;
    let _ = stream.close().await;
    drop(admission);
}
