use std::collections::HashMap;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::response::Response;
use futures_util::StreamExt;
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use super::contexts::{Context, Contexts};
use super::socket::{MESSAGE_BYTES, Refused, complete, optional_bool, policy_close, send_value, validation_message};
use super::wire::{WebError, WsAudio, received};
use super::{App, resolve_language, resolve_model};
use crate::server::http::{SpeechQuery, Transport, parse_query, parse_speech};
use crate::{AlignmentType, AsyncStream, Error};

type Delivery = crate::Result<(Option<crate::AudioChunk>, bool)>;
type Output = mpsc::Sender<(u64, Delivery)>;

/// The most streams one socket holds at once, those still finishing among them: without a
/// limit one client could take every place the model has.
const MAX_CONTEXTS: usize = 8;

pub(super) async fn upgrade(
    ws: WebSocketUpgrade,
    State(app): State<App>,
    Path(voice): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Response, WebError> {
    let mut parsed = parse_query(&query, Transport::WebSocket, &app.settings)?;
    let model = resolve_model(&app.engine, query.get("model_id").cloned()).await?;
    if !app.engine.get_voice_ids(&model).await?.contains(&voice) {
        return Err(Error::Catalog(format!("unknown voice: {voice}")).into());
    }
    parsed.language_code = Some(resolve_language(&app.engine, &model, parsed.language_code.as_deref()).await?);
    let admission = app.health.admit().ok_or(WebError::Unavailable)?;
    Ok(ws.max_message_size(MESSAGE_BYTES).max_frame_size(MESSAGE_BYTES).on_upgrade(move |socket| session(socket, app, model, voice, parsed, admission)))
}

async fn session(
    mut socket: WebSocket,
    app: App,
    model: String,
    voice: String,
    query: crate::server::http::SpeechQuery,
    _admission: crate::server::health::Admission,
) {
    let (output_tx, mut output_rx) = mpsc::channel(8);
    let mut contexts = Contexts::default();
    let mut initialized = false;
    let mut closing = false;
    // The server shuts down: the contexts finish what they have and the socket closes as going away.
    let mut away = false;
    let deadline = tokio::time::sleep(query.inactivity_timeout);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            frame = socket.next(), if !closing => match frame {
                Some(Ok(Message::Text(raw))) => {
                    deadline.as_mut().reset(tokio::time::Instant::now() + query.inactivity_timeout);
                    let Ok(value) = serde_json::from_str::<Value>(&raw) else { policy_close(&mut socket, "message must be valid JSON").await; break };
                    let Some(command) = value.as_object() else { policy_close(&mut socket, "message must be a JSON object").await; break };
                    match dispatch(command, &app, &model, &voice, &query, &output_tx, &mut contexts, &mut initialized, &mut closing).await {
                        Ok(()) => {}
                        Err(Refused::Context(id, error)) => if send_value(&mut socket, serde_json::json!({"contextId":id,"error":error})).await.is_err() { break },
                        Err(Refused::Socket(error)) => { policy_close(&mut socket, &error).await; break }
                    }
                }
                Some(Ok(Message::Binary(_))) => { policy_close(&mut socket, "binary messages are not supported").await; break }
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                _ => {}
            },
            output = output_rx.recv() => match output {
                Some((token, _)) if !contexts.has(token) => {}
                Some((token, Ok((Some(chunk), _)))) => {
                    // A context that still speaks is not inactive.
                    deadline.as_mut().reset(tokio::time::Instant::now() + query.inactivity_timeout);
                    let context = contexts.get_mut(token);
                    let alignment = if query.sync_alignment { chunk.alignment.clone() } else { None };
                    match context.encoder.push(&chunk) {
                        Ok(bytes) => if send_audio(&mut socket, bytes, alignment, &context.id).await.is_err() { break },
                        Err(error) => fail(&mut socket, ended(&mut contexts, token, &output_tx).0, error.to_string()).await,
                    }
                }
                Some((token, Ok((None, true)))) => {
                    let (mut context, current) = ended(&mut contexts, token, &output_tx);
                    let _ = context.stream.close().await;
                    let tail = match context.encoder.finish() {
                        Ok(tail) => tail,
                        Err(error) => { fail(&mut socket, context, error.to_string()).await; continue }
                    };
                    if !tail.is_empty() && send_audio(&mut socket, tail, None, &context.id).await.is_err() { break }
                    // A replaced stream's end is not the end of the context the client now holds.
                    if current && send_value(&mut socket, serde_json::json!({"contextId":context.id,"isFinal":true})).await.is_err() { break }
                }
                Some((token, Err(error))) => fail(&mut socket, ended(&mut contexts, token, &output_tx).0, error.to_string()).await,
                Some((_token, Ok((None, false)))) => {}
                None => break,
            },
            () = &mut deadline, if !closing => {
                policy_close(&mut socket, "inactivity timeout").await; break
            }
            () = app.health.draining(), if !closing => {
                (closing, away) = (true, true);
                for stream in contexts.current_streams() {
                    let _ = stream.finish().await;
                }
            }
        }
        if closing && contexts.is_empty() {
            complete(&mut socket, away).await;
            break;
        }
    }
    for stream in contexts.into_streams() {
        let _ = stream.cancel().await;
        let _ = stream.close().await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    command: &Map<String, Value>,
    app: &App,
    model: &str,
    voice: &str,
    query: &crate::server::http::SpeechQuery,
    output: &Output,
    contexts: &mut Contexts,
    initialized: &mut bool,
    closing: &mut bool,
) -> Result<(), Refused> {
    let allowed = [
        "text",
        "context_id",
        "voice_settings",
        "pronunciation_dictionary_locators",
        "xi_api_key",
        "authorization",
        "flush",
        "close_context",
        "close_socket",
    ];
    if let Some(field) = command.keys().filter(|key| !allowed.contains(&key.as_str())).min() {
        return Err(format!("unsupported message field: {field}").into());
    }
    let text = command.get("text").and_then(Value::as_str);
    if !*initialized && text != Some(" ") {
        return Err("first message text must be exactly \" \"".into());
    }
    if optional_bool(command, "close_socket")? {
        *closing = true;
        for stream in contexts.current_streams() {
            stream.finish().await.map_err(|error| error.to_string())?;
        }
        return Ok(());
    }
    let id = command.get("context_id").map_or(Ok("default"), |value| value.as_str().ok_or("context_id must be a string"))?.to_owned();
    if id.is_empty() {
        return Err("context_id must not be empty".into());
    }
    let close_context = optional_bool(command, "close_context")?;
    if close_context {
        // A context that already ended is closed: the socket's other contexts go on.
        if let Some(stream) = contexts.current(&id) {
            stream.finish().await.map_err(|error| error.to_string())?;
        }
        return Ok(());
    }
    if let Some(stream) =
        contexts.current(&id).filter(|_| command.contains_key("voice_settings"))
    {
        stream.finish().await.map_err(|error| error.to_string())?;
        create_context(command, &id, app, model, voice, query, output, contexts).await?;
        return Ok(());
    }
    if contexts.current(&id).is_none() {
        // A flush for a context that already ended has nothing to do.
        if text.is_none() {
            return Ok(());
        }
        create_context(command, &id, app, model, voice, query, output, contexts).await?;
        *initialized = true;
        return Ok(());
    }
    let stream = contexts.current(&id).expect("context was created");
    if let Some(text) = text.filter(|text| !matches!(*text, "" | " ")) {
        if !text.ends_with(' ') {
            return Err("text must end in a space".into());
        }
        stream.add_text(text).await.map_err(|error| error.to_string())?;
    }
    if optional_bool(command, "flush")? {
        stream.force_generate().await.map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn create_context(
    command: &Map<String, Value>,
    id: &str,
    app: &App,
    model: &str,
    voice: &str,
    query: &SpeechQuery,
    output: &Output,
    contexts: &mut Contexts,
) -> Result<(), Refused> {
    let mut speech = Map::new();
    speech.insert("text".into(), command.get("text").cloned().unwrap_or_else(|| Value::String(" ".into())));
    if let Some(settings) = command.get("voice_settings") {
        speech.insert("voice_settings".into(), settings.clone());
    }
    let speech = parse_speech(Value::Object(speech)).map_err(validation_message)?;
    if !matches!(speech.text.as_str(), "" | " ") && !speech.text.ends_with(' ') {
        return Err("text must end in a space".into());
    }
    if contexts.len() == MAX_CONTEXTS {
        return Err(Refused::Context(id.to_owned(), format!("a socket holds at most {MAX_CONTEXTS} contexts")));
    }
    let alignment = if query.sync_alignment { AlignmentType::Char } else { AlignmentType::None };
    let stream = app
        .engine
        .create_stream(model, voice, query.stream_params(&speech, app.engine.stream_params(), alignment))
        .await
        .map_err(|error| match error {
            Error::Busy(reason) => Refused::Context(id.to_owned(), reason),
            error => Refused::Socket(error.to_string()),
        })?;
    received(stream.id(), "websocket", "MultiStreamInput", None);
    // Behind a stream of its id that still finishes, its audio waits for that one's end:
    // both are sent under the one id.
    let (token, first) = contexts.insert(id.to_owned(), stream.clone(), query.output_format);
    if first {
        pump(token, stream.clone(), output.clone());
    }
    if !matches!(speech.text.as_str(), "" | " ") {
        stream.add_text(&speech.text).await.map_err(|error| error.to_string())?;
        if optional_bool(command, "flush")? {
            stream.force_generate().await.map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// Removes a stream whose audio ended and starts the audio of the one that waited behind it.
fn ended(contexts: &mut Contexts, token: u64, output: &Output) -> (Context, bool) {
    let (context, current) = contexts.remove(token);
    if let Some((next, stream)) = contexts.release(&context.id) {
        pump(next, stream, output.clone());
    }
    (context, current)
}

fn pump(token: u64, stream: AsyncStream, output: Output) {
    tokio::spawn(async move {
        loop {
            let delivery = stream.recv_marked().await;
            let finished = matches!(delivery, Ok((None, true)) | Err(_));
            if output.send((token, delivery)).await.is_err() || finished {
                break;
            }
        }
    });
}

async fn send_audio(
    socket: &mut WebSocket,
    bytes: Bytes,
    alignment: Option<crate::Alignment>,
    context_id: &str,
) -> Result<(), axum::Error> {
    let mut value = serde_json::to_value(WsAudio::audio(bytes, alignment)).expect("serializable response");
    value.as_object_mut().expect("response object").insert("contextId".into(), Value::String(context_id.to_owned()));
    send_value(socket, value).await
}

/// Ends a context the server failed and tells the client why: its other contexts go on.
async fn fail(socket: &mut WebSocket, context: Context, error: String) {
    tracing::warn!(error.message = error, "Response failed");
    let _ = context.stream.cancel().await;
    let _ = context.stream.close().await;
    let _ = send_value(socket, serde_json::json!({"contextId":context.id,"error":error})).await;
}

