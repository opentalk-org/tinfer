use std::collections::HashSet;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

use super::support::TestServer;

async fn receive_json(socket: &mut tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>) -> Value {
    let message = tokio::time::timeout(Duration::from_secs(2), socket.next()).await.unwrap().unwrap().unwrap();
    serde_json::from_str(message.to_text().unwrap()).unwrap()
}

#[tokio::test]
async fn contexts_are_isolated_and_drained_before_socket_close() {
    let server = TestServer::start().await;
    let (mut socket, _) = tokio_tungstenite::connect_async(
        server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000"),
    )
    .await
    .unwrap();
    for message in [
        json!({"context_id":"a","text":" "}),
        json!({"context_id":"a","text":"Alpha ","flush":true}),
        json!({"context_id":"b","text":"Beta ","flush":true}),
    ] {
        socket.send(Message::text(message.to_string())).await.unwrap();
    }
    let mut ids = HashSet::new();
    for _ in 0..2 {
        let event = receive_json(&mut socket).await;
        assert_eq!(event["isFinal"], false);
        ids.insert(event["contextId"].as_str().unwrap().to_owned());
    }
    assert_eq!(ids, HashSet::from(["a".to_owned(), "b".to_owned()]));
    socket.send(Message::text(json!({"close_socket":true}).to_string())).await.unwrap();
    let mut finals = HashSet::new();
    for _ in 0..2 {
        let event = receive_json(&mut socket).await;
        assert_eq!(event["isFinal"], true);
        finals.insert(event["contextId"].as_str().unwrap().to_owned());
    }
    assert_eq!(finals, ids);
    server.stop().await;
}

#[tokio::test]
async fn a_context_beyond_the_sockets_limit_is_refused_alone() {
    let server = TestServer::start().await;
    let (mut socket, _) = tokio_tungstenite::connect_async(
        server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000"),
    )
    .await
    .unwrap();
    for context in 0..9 {
        socket.send(Message::text(json!({"context_id":format!("c{context}"),"text":" "}).to_string())).await.unwrap();
    }
    let refused = receive_json(&mut socket).await;
    assert_eq!(refused["contextId"], "c8");
    assert!(refused["error"].as_str().unwrap().contains("at most 8"));
    socket.send(Message::text(r#"{"context_id":"c0","text":"Alpha ","flush":true}"#)).await.unwrap();
    assert_eq!(receive_json(&mut socket).await["contextId"], "c0");
    server.stop().await;
}

#[tokio::test]
async fn closing_a_context_that_is_not_there_leaves_the_others_speaking() {
    let server = TestServer::start().await;
    let (mut socket, _) = tokio_tungstenite::connect_async(
        server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000"),
    )
    .await
    .unwrap();
    socket.send(Message::text(r#"{"context_id":"a","text":" "}"#)).await.unwrap();
    socket.send(Message::text(r#"{"context_id":"missing","close_context":true}"#)).await.unwrap();
    socket.send(Message::text(r#"{"context_id":"a","text":"Alpha ","flush":true}"#)).await.unwrap();
    let event = receive_json(&mut socket).await;
    assert_eq!((event["contextId"].as_str(), event.get("error")), (Some("a"), None));
    server.stop().await;
}

#[tokio::test]
async fn context_settings_and_control_types_are_validated() {
    let server = TestServer::start().await;
    let (mut socket, _) = tokio_tungstenite::connect_async(
        server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000"),
    )
    .await
    .unwrap();
    socket.send(Message::text(r#"{"text":" ","voice_settings":{"speed":1.1}}"#)).await.unwrap();
    socket.send(Message::text(r#"{"text":"Hello ","flush":"yes"}"#)).await.unwrap();
    assert!(receive_json(&mut socket).await["error"].as_str().unwrap().contains("flush must be boolean"));

    let (mut socket, _) = tokio_tungstenite::connect_async(
        server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000"),
    )
    .await
    .unwrap();
    socket.send(Message::text(r#"{"text":" ","unknown":true}"#)).await.unwrap();
    assert!(receive_json(&mut socket).await["error"].as_str().unwrap().contains("unsupported message field"));
    server.stop().await;
}

async fn connect_multi(
    server: &TestServer,
) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>> {
    let url = server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000");
    tokio_tungstenite::connect_async(url).await.unwrap().0
}

#[tokio::test]
async fn close_socket_without_open_contexts_closes_the_socket() {
    let server = TestServer::start().await;
    let mut socket = connect_multi(&server).await;
    socket.send(Message::text(json!({"context_id":"a","text":" "}).to_string())).await.unwrap();
    socket.send(Message::text(json!({"context_id":"a","close_context":true}).to_string())).await.unwrap();
    assert_eq!(receive_json(&mut socket).await["isFinal"], true);
    socket.send(Message::text(json!({"close_socket":true}).to_string())).await.unwrap();
    let message = tokio::time::timeout(Duration::from_secs(2), socket.next()).await.unwrap().unwrap().unwrap();
    assert!(matches!(message, Message::Close(_)));
    server.stop().await;
}

#[tokio::test]
async fn recreated_context_is_not_closed_by_its_predecessor() {
    let server = TestServer::start().await;
    let mut socket = connect_multi(&server).await;
    for message in [
        json!({"context_id":"a","text":" "}),
        json!({"context_id":"a","text":"Alpha ","flush":true}),
        json!({"context_id":"a","text":"Beta ","voice_settings":{"speed":1.1},"flush":true}),
    ] {
        socket.send(Message::text(message.to_string())).await.unwrap();
    }
    let mut audio = 0;
    while audio < 2 {
        let event = receive_json(&mut socket).await;
        assert_ne!(event["isFinal"], true, "replacing a context must not end it");
        audio += 1;
    }
    socket.send(Message::text(json!({"context_id":"a","close_context":true}).to_string())).await.unwrap();
    loop {
        let event = receive_json(&mut socket).await;
        if event["isFinal"] == true {
            break;
        }
    }
    server.stop().await;
}

#[tokio::test]
async fn idle_socket_is_closed_after_the_inactivity_timeout() {
    let server = TestServer::start().await;
    let url = server.ws_url("/v1/text-to-speech/default/multi-stream-input?model_id=stub&output_format=pcm_24000&inactivity_timeout=1");
    let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    assert_eq!(receive_json(&mut socket).await["error"], "inactivity timeout");
    let url = server.ws_url("/v1/text-to-speech/default/stream-input?model_id=stub&output_format=pcm_24000&inactivity_timeout=1");
    let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    assert_eq!(receive_json(&mut socket).await["error"], "inactivity timeout");
    server.stop().await;
}
