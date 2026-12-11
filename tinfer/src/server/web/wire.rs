use std::collections::HashMap;
use std::time::Duration;

use axum::Json;
use axum::body::Bytes;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::audio::{AudioEncoder, AudioFormat};
use crate::{AudioChunk, Error, ModelInfo};

#[derive(Serialize)]
pub(crate) struct HealthResponse {
    pub ready: bool,
    pub status: &'static str,
}

#[derive(Serialize)]
pub(crate) struct LiveResponse {
    pub live: bool,
    pub status: &'static str,
}

#[derive(Serialize)]
pub(crate) struct LanguageResponse {
    language_id: String,
    name: String,
}

#[derive(Serialize)]
pub(crate) struct ModelResponse {
    model_id: String,
    name: String,
    can_do_text_to_speech: bool,
    languages: Vec<LanguageResponse>,
    default_language: String,
}

#[derive(Serialize)]
pub(crate) struct VoiceResponse {
    voice_id: String,
    name: String,
    category: &'static str,
    labels: HashMap<String, String>,
    model_id: String,
}

impl VoiceResponse {
    pub(crate) fn new(voice_id: String, model_id: String) -> Self {
        Self { name: voice_id.clone(), voice_id, category: "generated", labels: HashMap::new(), model_id }
    }
}

#[derive(Serialize)]
pub(crate) struct VoicesResponse {
    pub voices: Vec<VoiceResponse>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Timing {
    pub characters: Vec<String>,
    pub character_start_times_seconds: Vec<f64>,
    pub character_end_times_seconds: Vec<f64>,
}

#[derive(Serialize)]
pub(crate) struct TimedAudio {
    pub audio_base64: String,
    pub alignment: Timing,
    pub normalized_alignment: Timing,
}

impl From<crate::Alignment> for Timing {
    fn from(alignment: crate::Alignment) -> Self {
        Self {
            characters: alignment.items.iter().map(|item| item.item.clone()).collect(),
            character_start_times_seconds: alignment.items.iter().map(|item| item.start_ms as f64 / 1000.0).collect(),
            character_end_times_seconds: alignment.items.iter().map(|item| item.end_ms as f64 / 1000.0).collect(),
        }
    }
}

#[derive(Serialize)]
pub(crate) struct WsAudio {
    pub audio: String,
    #[serde(rename = "isFinal")]
    pub is_final: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alignment: Option<WsAlignment>,
    #[serde(rename = "normalizedAlignment", skip_serializing_if = "Option::is_none")]
    pub normalized_alignment: Option<WsAlignment>,
}

impl WsAudio {
    pub(crate) fn audio(bytes: Bytes, alignment: Option<crate::Alignment>) -> Self {
        use base64::Engine as _;
        let alignment = alignment.map(WsAlignment::from);
        Self {
            audio: base64::engine::general_purpose::STANDARD.encode(bytes),
            is_final: false,
            normalized_alignment: alignment.clone(),
            alignment,
        }
    }

    pub(crate) fn final_message() -> Self {
        Self { audio: String::new(), is_final: true, alignment: None, normalized_alignment: None }
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct WsAlignment {
    chars: Vec<String>,
    #[serde(rename = "charStartTimesMs")]
    char_start_times_ms: Vec<u64>,
    #[serde(rename = "charDurationsMs")]
    char_durations_ms: Vec<u64>,
}

impl From<crate::Alignment> for WsAlignment {
    fn from(alignment: crate::Alignment) -> Self {
        Self {
            chars: alignment.items.iter().map(|item| item.item.clone()).collect(),
            char_start_times_ms: alignment.items.iter().map(|item| item.start_ms).collect(),
            char_durations_ms: alignment.items.iter().map(|item| item.end_ms.saturating_sub(item.start_ms)).collect(),
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    detail: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    status: u16,
    message: String,
}

pub(crate) enum WebError {
    Validation(String),
    Issue { location: Vec<&'static str>, message: &'static str, kind: &'static str },
    Engine(Error),
    Audio(crate::audio::AudioError),
    Unavailable,
}

impl std::fmt::Display for WebError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation(message) => formatter.write_str(message),
            Self::Issue { message, .. } => formatter.write_str(message),
            Self::Engine(error) => error.fmt(formatter),
            Self::Audio(error) => error.fmt(formatter),
            Self::Unavailable => formatter.write_str("server is not accepting requests"),
        }
    }
}

impl From<Error> for WebError {
    fn from(error: Error) -> Self {
        Self::Engine(error)
    }
}

/// How long a client may take to accept one part of its audio. One that stopped reading while
/// its connection stays open would hold its stream's place for as long as TCP waits.
pub(crate) const STALLED: Duration = Duration::from_secs(30);

/// Logs a request once its stream is open, with the fields the gRPC frontend logs: what
/// kind of request it is and, when it came whole, its text.
pub(crate) fn received(stream: u64, system: &'static str, method: &'static str, text: Option<&str>) {
    crate::log::of(stream).in_scope(|| tracing::info!(rpc.system = system, rpc.method = method, tts.text = text, "Request received"));
}

impl IntoResponse for WebError {
    fn into_response(self) -> Response {
        let refused = |status: StatusCode, message: &str| tracing::warn!(rpc.system = "http", http.response.status_code = status.as_u16(), error.message = message, "Request refused");
        let (status, message) = match self {
            Self::Validation(message) => (StatusCode::UNPROCESSABLE_ENTITY, message),
            Self::Issue { location, message, kind } => {
                refused(StatusCode::UNPROCESSABLE_ENTITY, &message);
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(serde_json::json!({
                        "detail": [{"loc": location, "msg": message, "type": kind}]
                    })),
                )
                    .into_response();
            }
            Self::Engine(Error::Catalog(message)) => (StatusCode::NOT_FOUND, message),
            Self::Engine(Error::Busy(message)) => (StatusCode::SERVICE_UNAVAILABLE, message),
            // The client's own mistake is told apart from a failure here, which it may retry.
            Self::Engine(error @ (Error::Validation(_) | Error::Unsupported { .. })) => (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()),
            Self::Engine(error @ Error::Shutdown) => (StatusCode::SERVICE_UNAVAILABLE, error.to_string()),
            Self::Engine(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
            Self::Audio(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
            Self::Unavailable => (StatusCode::SERVICE_UNAVAILABLE, "server is not accepting synthesis requests".into()),
        };
        refused(status, &message);
        let body = ErrorBody { detail: ErrorDetail { status: status.as_u16(), message } };
        (status, Json(body)).into_response()
    }
}

pub(crate) fn encode(chunk: AudioChunk, format: AudioFormat) -> Result<Bytes, WebError> {
    let mut encoder = AudioEncoder::new(format, chunk.sample_rate).map_err(WebError::Audio)?;
    let mut output = encoder.push(&chunk.audio).map_err(WebError::Audio)?.to_vec();
    output.extend_from_slice(&encoder.finish().map_err(WebError::Audio)?);
    Ok(Bytes::from(output))
}

/// Keeps resampler and codec state across a stream's chunks, so its audio has no
/// padding or container restarts at chunk boundaries.
pub(crate) struct ChunkEncoder {
    format: AudioFormat,
    encoder: Option<AudioEncoder>,
}

impl ChunkEncoder {
    pub(crate) fn new(format: AudioFormat) -> Self {
        Self { format, encoder: None }
    }

    pub(crate) fn push(&mut self, chunk: &AudioChunk) -> Result<Bytes, WebError> {
        let encoder = match &mut self.encoder {
            Some(encoder) => encoder,
            None => self.encoder.insert(AudioEncoder::new(self.format, chunk.sample_rate).map_err(WebError::Audio)?),
        };
        encoder.push(&chunk.audio).map_err(WebError::Audio)
    }

    /// Returns the buffered tail; empty when the stream produced no audio.
    pub(crate) fn finish(&mut self) -> Result<Bytes, WebError> {
        let Some(encoder) = self.encoder.as_mut() else { return Ok(Bytes::new()) };
        encoder.finish().map_err(WebError::Audio)
    }
}

pub(crate) fn format_model(info: ModelInfo) -> ModelResponse {
    let languages =
        info.supported_languages.into_iter().map(|language_id| LanguageResponse { name: language_id.clone(), language_id }).collect();
    ModelResponse {
        name: info.model_id.clone(),
        model_id: info.model_id,
        can_do_text_to_speech: true,
        languages,
        default_language: info.default_language,
    }
}
