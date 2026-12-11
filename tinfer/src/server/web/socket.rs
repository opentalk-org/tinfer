//! What both WebSocket endpoints do with a socket: send under a time limit, and close it
//! with the reason a client can act on.

use axum::extract::ws::{CloseFrame, Message, WebSocket};
use serde_json::{Map, Value, json};

use super::wire::{STALLED, WebError};

/// The largest message a client may send: text arrives in sentences, and the default limit
/// of the socket library is 64 MiB a message.
pub(super) const MESSAGE_BYTES: usize = 1 << 20;

/// Why a message was not acted on: a mistake in it closes the socket, and a context there is
/// no room for is refused alone, with the socket's other contexts going on.
pub(super) enum Refused {
    Socket(String),
    Context(String, String),
}

impl<T: Into<String>> From<T> for Refused {
    fn from(error: T) -> Self {
        Self::Socket(error.into())
    }
}

pub(super) async fn send(socket: &mut WebSocket, message: Message) -> Result<(), axum::Error> {
    match tokio::time::timeout(STALLED, socket.send(message)).await {
        Ok(sent) => sent,
        Err(_) => {
            tracing::warn!(rpc.system = "websocket", "Client stopped reading");
            Err(axum::Error::new("the client stopped reading"))
        }
    }
}

pub(super) async fn send_value(socket: &mut WebSocket, value: Value) -> Result<(), axum::Error> {
    send(socket, Message::Text(value.to_string().into())).await
}

/// Closes a socket whose audio is complete, as going away when the server shuts down.
pub(super) async fn complete(socket: &mut WebSocket, away: bool) {
    let frame = if away { CloseFrame { code: 1001, reason: "server is shutting down".into() } } else { CloseFrame { code: 1000, reason: "complete".into() } };
    let _ = send(socket, Message::Close(Some(frame))).await;
}

/// Ends a stream the server failed: the client is told, where a bare close would leave its
/// audio looking whole.
pub(super) async fn failure_close(socket: &mut WebSocket, error: String) {
    tracing::warn!(error.message = error, "Response failed");
    let _ = send_value(socket, json!({"error": error})).await;
    let _ = send(socket, Message::Close(Some(CloseFrame { code: 1011, reason: "stream failed".into() }))).await;
}

pub(super) async fn policy_close(socket: &mut WebSocket, error: &str) {
    tracing::warn!(rpc.system = "websocket", error.message = error, "Connection closed");
    let _ = send_value(socket, json!({"error":error})).await;
    let _ = send(socket, Message::Close(Some(CloseFrame { code: 1008, reason: error.into() }))).await;
}

pub(super) fn optional_bool(object: &Map<String, Value>, field: &str) -> Result<bool, String> {
    match object.get(field) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("{field} must be boolean")),
    }
}

pub(super) fn validation_message(error: WebError) -> String {
    match error {
        WebError::Validation(message) => message,
        _ => "invalid speech request".into(),
    }
}
