use std::collections::HashMap;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{Transport, parse_query, parse_speech};
use crate::audio::AudioEncoding;
use crate::server::web::wire::{ChunkEncoder, STALLED, TimedAudio, Timing, WebError, received};
use crate::server::web::{App, resolve_language, resolve_model};
use crate::markup::Input;
use crate::{Alignment, AlignmentType};

pub(crate) async fn speech_stream(
    State(app): State<App>,
    Path(voice): Path<String>,
    Query(query): Query<HashMap<String, String>>,
    Json(value): Json<serde_json::Value>,
) -> Result<Response, WebError> {
    stream(app, voice, query, value, false).await
}

pub(crate) async fn timing_stream(
    State(app): State<App>,
    Path(voice): Path<String>,
    Query(query): Query<HashMap<String, String>>,
    Json(value): Json<serde_json::Value>,
) -> Result<Response, WebError> {
    stream(app, voice, query, value, true).await
}

async fn stream(
    app: App,
    voice: String,
    query: HashMap<String, String>,
    value: serde_json::Value,
    timed: bool,
) -> Result<Response, WebError> {
    let mut request = parse_speech(value)?;
    if request.text.trim().is_empty() {
        return Err(WebError::Validation("text must contain speech content".into()));
    }
    let parsed = parse_query(&query, Transport::Http, &app.settings)?;
    if parsed.output_format.encoding == AudioEncoding::WavPcm16 {
        return Err(WebError::Validation("WAV output is not supported for streaming".into()));
    }
    let admission = app.health.admit().ok_or(WebError::Unavailable)?;
    let model = resolve_model(&app.engine, request.model_id.clone()).await?;
    request.language_code = Some(resolve_language(&app.engine, &model, request.language_code.as_deref()).await?);
    let params = request.stream_params(app.engine.stream_params(), if timed { AlignmentType::Char } else { AlignmentType::None });
    let stream = app.engine.create_stream(&model, &voice, params).await?;
    received(stream.id(), "http", if timed { "TextToSpeechStreamTimed" } else { "TextToSpeechStream" }, Some(&request.text));
    stream.complete(vec![Input::Text(request.text.clone())]).await?;
    let (sender, receiver) = mpsc::channel::<Result<Bytes, String>>(4);
    tokio::spawn(async move {
        let mut stalled = false;
        let mut encoder = ChunkEncoder::new(parsed.output_format);
        loop {
            let (payload, last) = match stream.recv_marked().await {
                Ok((Some(chunk), _)) => (encoder.push(&chunk).map(|bytes| record(bytes, chunk.alignment.unwrap_or_default(), timed)), false),
                Ok((None, _)) => match encoder.finish() {
                    Ok(tail) if tail.is_empty() => break,
                    tail => (tail.map(|tail| record(tail, Alignment::default(), timed)), true),
                },
                Err(error) => (Err(WebError::Engine(error)), true),
            };
            // An error sent as the body's next part breaks the response off, where a body
            // that just ended would read as all of the audio.
            let payload = payload.map_err(|error| error.to_string());
            if let Err(failure) = &payload {
                tracing::warn!(error.message = failure, "Response failed");
            }
            let failed = payload.is_err();
            // A client that stopped reading while its connection stays open would hold the
            // stream's place for as long as TCP waits.
            if !matches!(tokio::time::timeout(STALLED, sender.send(payload)).await, Ok(Ok(()))) {
                let _ = stream.cancel().await;
                stalled = true;
                break;
            }
            if last || failed {
                break;
            }
        }
        let _ = stream.close().await;
        drop(admission);
        // A client that reads again finds its response broken off, not ended as if it were whole.
        if stalled {
            let _ = sender.send(Err("the client stopped reading".into())).await;
        }
    });
    let content_type = if timed { "text/event-stream" } else { mime(parsed.output_format.encoding) };
    Ok(([(header::CONTENT_TYPE, content_type)], Body::from_stream(ReceiverStream::new(receiver))).into_response())
}

fn record(bytes: Bytes, alignment: Alignment, timed: bool) -> Bytes {
    if !timed {
        return bytes;
    }
    let timing = Timing::from(alignment);
    let record = TimedAudio {
        audio_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        alignment: timing.clone(),
        normalized_alignment: timing,
    };
    let mut json = serde_json::to_vec(&record).expect("timed response is serializable");
    json.push(b'\n');
    Bytes::from(json)
}

fn mime(encoding: AudioEncoding) -> &'static str {
    match encoding {
        AudioEncoding::Mp3 => "audio/mpeg",
        AudioEncoding::Opus => "audio/ogg",
        AudioEncoding::WavPcm16 => "audio/wav",
        _ => "application/octet-stream",
    }
}
