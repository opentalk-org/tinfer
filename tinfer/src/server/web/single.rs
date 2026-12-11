use std::collections::HashMap;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::response::Response;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use super::socket::{MESSAGE_BYTES, complete, failure_close, optional_bool, policy_close, send_value, validation_message};
use super::wire::{ChunkEncoder, WebError, WsAudio, received};
use super::{App, resolve_language, resolve_model};
use crate::server::http::{Speech, SpeechQuery, Transport, parse_query, parse_speech};
use crate::{AlignmentType, AsyncStream, Error};

pub(super) async fn upgrade(
    ws: WebSocketUpgrade,
    State(app): State<App>,
    Path(voice): Path<String>,
    Query(values): Query<HashMap<String, String>>,
) -> Result<Response, WebError> {
    let mut query = parse_query(&values, Transport::WebSocket, &app.settings)?;
    let model = resolve_model(&app.engine, values.get("model_id").cloned()).await?;
    if !app.engine.get_voice_ids(&model).await?.contains(&voice) {
        return Err(Error::Catalog(format!("unknown voice: {voice}")).into());
    }
    query.language_code = Some(resolve_language(&app.engine, &model, query.language_code.as_deref()).await?);
    let admission = app.health.admit().ok_or(WebError::Unavailable)?;
    Ok(ws.max_message_size(MESSAGE_BYTES).max_frame_size(MESSAGE_BYTES).on_upgrade(move |socket| session(socket, app, model, voice, query, admission)))
}

async fn session(
    mut socket: WebSocket,
    app: App,
    model: String,
    voice: String,
    query: SpeechQuery,
    _admission: crate::server::health::Admission,
) {
    let (audio_tx, mut audio_rx) = mpsc::channel(4);
    let mut stream: Option<AsyncStream> = None;
    let mut initial: Option<Speech> = None;
    let mut pump = None;
    let mut finalized = false;
    // The server shuts down: what was sent is spoken to its end and the socket closes as going away.
    let mut away = false;
    let mut encoder = ChunkEncoder::new(query.output_format);
    let deadline = tokio::time::sleep(query.inactivity_timeout);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            // Text that comes once the server shuts down is not taken: the stream is finished.
            frame = socket.next(), if !away => match frame {
                Some(Ok(Message::Text(raw))) => {
                    deadline.as_mut().reset(tokio::time::Instant::now() + query.inactivity_timeout);
                    let result = if let Some(active) = &stream {
                        dispatch(&raw, active, initial.as_ref().expect("stream has initial settings")).await
                    } else {
                        initialize(&raw, &app, &model, &voice, &query, &audio_tx).await.map(|(created, speech, task)| {
                            stream = Some(created);
                            initial = Some(speech);
                            pump = Some(task);
                            false
                        })
                    };
                    match result {
                        Ok(done) if done => {
                            finalized = stream.as_ref().expect("initialized stream").finish().await.is_ok();
                        }
                        Ok(_) => {}
                        Err(error) => { policy_close(&mut socket, &error).await; break }
                    }
                }
                Some(Ok(Message::Binary(_))) => { policy_close(&mut socket, "binary messages are not supported").await; break }
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            },
            delivery = audio_rx.recv(), if stream.is_some() => match delivery {
                Some(Ok((Some(chunk), _))) => {
                    // A stream that still speaks is not inactive.
                    deadline.as_mut().reset(tokio::time::Instant::now() + query.inactivity_timeout);
                    let alignment = if query.sync_alignment { chunk.alignment.clone() } else { None };
                    let bytes = match encoder.push(&chunk) {
                        Ok(bytes) => bytes,
                        Err(error) => { failure_close(&mut socket, error.to_string()).await; break }
                    };
                    if send_value(&mut socket, serde_json::to_value(WsAudio::audio(bytes, alignment)).expect("serializable response")).await.is_err() { break }
                }
                Some(Ok((None, true))) => {
                    let tail = match encoder.finish() {
                        Ok(tail) => tail,
                        Err(error) => { failure_close(&mut socket, error.to_string()).await; break }
                    };
                    if !tail.is_empty() && send_value(&mut socket, serde_json::to_value(WsAudio::audio(tail, None)).expect("serializable response")).await.is_err() { break }
                    let _ = send_value(&mut socket, serde_json::to_value(WsAudio::final_message()).expect("serializable response")).await;
                    complete(&mut socket, away).await;
                    break;
                }
                Some(Err(error)) => { failure_close(&mut socket, error.to_string()).await; break }
                None => break,
                Some(Ok((None, false))) => {}
            },
            () = &mut deadline, if !finalized => {
                policy_close(&mut socket, "inactivity timeout").await; break
            }
            () = app.health.draining(), if !away => {
                away = true;
                let Some(stream) = &stream else { complete(&mut socket, away).await; break };
                finalized = finalized || stream.finish().await.is_ok();
            }
        }
    }
    if let Some(stream) = stream {
        if !finalized {
            let _ = stream.cancel().await;
        }
        let _ = stream.close().await;
    }
    if let Some(pump) = pump {
        pump.abort();
    }
}

async fn initialize(
    raw: &str,
    app: &App,
    model: &str,
    voice: &str,
    query: &SpeechQuery,
    output: &mpsc::Sender<crate::Result<(Option<crate::AudioChunk>, bool)>>,
) -> Result<(AsyncStream, Speech, tokio::task::JoinHandle<()>), String> {
    let value = serde_json::from_str::<Value>(raw).map_err(|_| "message must be valid JSON")?;
    let mut object = value.as_object().cloned().ok_or("message must be a JSON object")?;
    if object.get("text") != Some(&Value::String(" ".into())) {
        return Err("first message text must be exactly \" \"".into());
    }
    for field in ["xi-api-key", "authorization", "pronunciation_dictionary_locators"] {
        object.remove(field);
    }
    let speech = parse_speech(Value::Object(object)).map_err(validation_message)?;
    let alignment = if query.sync_alignment { AlignmentType::Char } else { AlignmentType::None };
    let stream = app
        .engine
        .create_stream(model, voice, query.stream_params(&speech, app.engine.stream_params(), alignment))
        .await
        .map_err(|error| error.to_string())?;
    received(stream.id(), "websocket", "StreamInput", None);
    let audio_stream = stream.clone();
    let output = output.clone();
    let pump = tokio::spawn(async move {
        loop {
            let delivery = audio_stream.recv_marked().await;
            let finished = matches!(delivery, Ok((None, true)) | Err(_));
            if output.send(delivery).await.is_err() || finished {
                break;
            }
        }
    });
    Ok((stream, speech, pump))
}

async fn dispatch(raw: &str, stream: &AsyncStream, initial: &Speech) -> Result<bool, String> {
    let value = serde_json::from_str::<Value>(raw).map_err(|_| "message must be valid JSON")?;
    let object = value.as_object().ok_or("message must be a JSON object")?;
    let allowed = ["text", "try_trigger_generation", "voice_settings", "flush"];
    if let Some(field) = object.keys().filter(|key| !allowed.contains(&key.as_str())).min() {
        return Err(format!("unsupported message field: {field}"));
    }
    let text = object.get("text").and_then(Value::as_str).ok_or("text is required and must be a string")?;
    validate_settings(object, text, initial)?;
    let flush = optional_bool(object, "flush")?;
    let trigger = optional_bool(object, "try_trigger_generation")?;
    if text.is_empty() {
        return Ok(true);
    }
    if !text.ends_with(' ') {
        return Err("text must end in a space".into());
    }
    if text != " " {
        stream.add_text(text).await.map_err(|error| error.to_string())?;
    }
    if flush {
        stream.force_generate().await.map_err(|error| error.to_string())?;
    } else if trigger {
        stream.try_generate().await.map_err(|error| error.to_string())?;
    }
    Ok(false)
}

fn validate_settings(object: &Map<String, Value>, text: &str, initial: &Speech) -> Result<(), String> {
    if let Some(settings) = object.get("voice_settings") {
        let parsed = parse_speech(json!({"text":text,"voice_settings":settings})).map_err(validation_message)?;
        if parsed.voice_settings != initial.voice_settings {
            return Err("voice_settings cannot change after initialization".into());
        }
    }
    Ok(())
}

