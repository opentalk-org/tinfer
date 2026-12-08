//! WebSocket and gRPC sessions against a real StyleTTS2 export on a GPU. Run with
//! `TINFER_STYLETTS2_EXPORT=… cargo test --release --features cuda --test styletts2_protocols -- --ignored`.
#![cfg(feature = "cuda")]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use futures_util::future::join_all;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tinfer::server::pb::input_event::Event as Input;
use tinfer::server::pb::output_event::Event;
use tinfer::server::pb::speech_service_client::SpeechServiceClient;
use tinfer::server::pb::{self, Empty};
use tinfer::server::{GrpcServer, HealthState, WebConfig, WebServer};
use tinfer::{AsyncEngine, Device, Engine, ModelConfig};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::Message;

mod common;

const OPEN: &str = r#"<speak xmlns="http://www.w3.org/2001/10/synthesis" xmlns:tts="urn:speech:tts:1" version="1.1" xml:lang="en-US">"#;

struct Servers {
    engine: Engine,
    web: WebServer,
    web_address: SocketAddr,
    grpc: GrpcServer,
    grpc_address: SocketAddr,
    voice: String,
}

async fn start() -> Servers {
    let path = std::env::var("TINFER_STYLETTS2_EXPORT").expect("TINFER_STYLETTS2_EXPORT names a StyleTTS2 export");
    let voice = std::fs::read_dir(Path::new(&path).join("voices"))
        .unwrap()
        .map(|entry| entry.unwrap().path().file_stem().unwrap().to_string_lossy().into_owned())
        .next()
        .expect("the export has a voice");
    let model = ModelConfig {
        id: "magda".into(),
        model: "styletts2".into(),
        path: path.into(),
        device: Device::Auto,
        max_batch: 16,
        max_streams: 128,
        settings: json!({
            "use_diffusion": true, "diffusion_steps": 5, "embedding_scale": 1.0, "style_interpolation_factor": 0.7,
            "alpha": 0.3, "beta": 0.7, "speed": 1.0, "phonemized": false, "seed": null, "apply_text_normalization": "auto"
        }),
    };
    let mut config = common::config(vec![model]);
    config.engine.engine_timeout_ms = 5;
    let loading = Instant::now();
    let engine = Engine::new(config.clone()).unwrap();
    eprintln!("model load {:.2} s", loading.elapsed().as_secs_f64());
    let health = Arc::new(HealthState::new());
    let settings = common::web_settings(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    let web =
        WebServer::new(AsyncEngine::new(engine.clone()), health.clone(), WebConfig { settings, shutdown_grace: Duration::from_secs(1) });
    let web_address = web.start().await.unwrap();
    let grpc = GrpcServer::new(AsyncEngine::new(engine.clone()), health, config.grpc, Duration::from_secs(1));
    let grpc_address = grpc.start().await.unwrap();
    Servers { engine, web, web_address, grpc, grpc_address, voice }
}

struct Session {
    bytes: usize,
    characters: usize,
    first: Duration,
    total: Duration,
}

/// Plays a client typing text into the WebSocket in pieces, then closing the input.
async fn websocket(servers: &Servers, format: &str) -> Session {
    let url = format!(
        "ws://{}/v1/text-to-speech/{}/stream-input?model_id=magda&output_format={format}&sync_alignment=true",
        servers.web_address, servers.voice
    );
    let (mut socket, _) = tokio_tungstenite::connect_async_with_config(url, None, true).await.unwrap();
    let started = Instant::now();
    socket.send(Message::text(r#"{"text":" "}"#)).await.unwrap();
    for piece in ["The native runtime ", "streams this text ", "as it arrives. ", "Then it finishes ", "the second sentence. "] {
        socket.send(Message::text(json!({ "text": piece }).to_string())).await.unwrap();
    }
    socket.send(Message::text(r#"{"text":""}"#)).await.unwrap();
    let (mut bytes, mut characters, mut first) = (0, 0, None);
    loop {
        let message = tokio::time::timeout(Duration::from_secs(30), socket.next()).await.unwrap().unwrap().unwrap();
        let Message::Text(text) = message else { continue };
        let value: Value = serde_json::from_str(&text).unwrap();
        assert!(value["error"].is_null(), "WebSocket error: {value}");
        if value["isFinal"] == true {
            break;
        }
        let audio = base64::engine::general_purpose::STANDARD.decode(value["audio"].as_str().unwrap()).unwrap();
        first.get_or_insert(started.elapsed());
        bytes += audio.len();
        characters += value["alignment"]["chars"].as_array().map_or(0, Vec::len);
    }
    Session { bytes, characters, first: first.expect("the WebSocket sent audio"), total: started.elapsed() }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a CUDA GPU and TINFER_STYLETTS2_EXPORT naming an export with a voice"]
async fn websocket_and_grpc_stream_real_speech() {
    let servers = start().await;

    let Session { bytes, characters, first, .. } = websocket(&servers, "pcm_24000").await;
    eprintln!("WebSocket pcm: {:.2} s of audio, {characters} aligned characters, first audio after {first:?}", bytes as f32 / 48_000.0);
    assert!(bytes > 48_000 && characters > 40, "the WebSocket rendered both sentences with alignment");
    let Session { bytes, first, .. } = websocket(&servers, "mp3_44100_128").await;
    eprintln!("WebSocket mp3: {bytes} bytes, first audio after {first:?}");
    assert!(bytes > 10_000, "the WebSocket encoded MP3");

    let mut client = SpeechServiceClient::connect(format!("http://{}", servers.grpc_address)).await.unwrap();
    let config = pb::Config {
        model: "tinfer/magda".into(),
        default_voice: Some(format!("tinfer/{}", servers.voice)),
        annotations: vec!["word".into()],
        ..Default::default()
    };
    let ssml = format!("{OPEN}<p>Hello from gRPC.</p><break time=\"200ms\"/><p>Words carry their timings.</p></speak>");
    let result = client.synthesize(pb::Request { config: Some(config.clone()), ssml: ssml.clone() }).await.unwrap().into_inner();
    let Some(pb::result::AudioOutput::Audio(audio)) = result.audio_output else { panic!("expected byte audio") };
    let words = result.annotations.unwrap().items.into_iter().filter(|item| item.kind == "word").collect::<Vec<_>>();
    eprintln!(
        "gRPC unary: {:.2} s of audio, words {:?}",
        audio.len() as f32 / 48_000.0,
        words.iter().map(|word| (&word.value, word.start_us.unwrap_or_default() / 1000)).collect::<Vec<_>>()
    );
    assert!(audio.len() > 48_000 && words.len() == 7, "unary rendered every word with a timing");
    assert!(words.windows(2).all(|pair| pair[0].start_us <= pair[1].start_us), "word timings increase");

    let (input, rx) = mpsc::channel(16);
    input.send(pb::InputEvent { sequence: 1, event: Some(Input::Config(config)) }).await.unwrap();
    let mut output = client.synthesize_incremental(ReceiverStream::new(rx)).await.unwrap().into_inner();
    for (sequence, chunk) in [(2, format!("{OPEN}Incremental ")), (3, "input arrives in ".into()), (4, "pieces.</speak>".into())] {
        input.send(pb::InputEvent { sequence, event: Some(Input::SsmlChunk(chunk)) }).await.unwrap();
    }
    input.send(pb::InputEvent { sequence: 5, event: Some(Input::Finish(Empty {})) }).await.unwrap();
    let mut audio = 0;
    let mut ended = false;
    while let Some(event) = output.message().await.unwrap() {
        match event.event.unwrap() {
            Event::Audio(chunk) => audio += chunk.len(),
            Event::End(end) => ended = !end.cancelled,
            _ => {}
        }
    }
    eprintln!("gRPC incremental: {:.2} s of audio", audio as f32 / 48_000.0);
    assert!(ended && audio > 24_000, "the incremental call rendered and ended");

    servers.grpc.stop().await.unwrap();
    servers.web.stop().await.unwrap();
    servers.engine.stop().unwrap();
}

fn percentile(sorted: &[Duration], fraction: f64) -> Duration {
    sorted[((sorted.len() - 1) as f64 * fraction).round() as usize]
}

/// Time to first audio and audio rendered per second of wall time, with more and more
/// WebSocket clients sending the same two sentences at once. Measurements, not checks.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a CUDA GPU and TINFER_STYLETTS2_EXPORT naming an export with a voice"]
async fn websocket_latency_and_throughput() {
    let servers = start().await;
    // The first burst after load: nothing has run yet, so it pays every cold-start cost.
    round(&servers, "cold", 16).await;
    for streams in [1, 2, 4, 8, 16, 32, 64] {
        round(&servers, "", streams).await;
    }
    servers.grpc.stop().await.unwrap();
    servers.web.stop().await.unwrap();
    servers.engine.stop().unwrap();
}

/// `streams` WebSocket sessions at once; prints their first-audio and completion latencies.
async fn round(servers: &Servers, label: &str, streams: usize) {
    let started = Instant::now();
    let sessions = join_all((0..streams).map(|_| websocket(servers, "pcm_24000"))).await;
    let wall = started.elapsed();
    let mut first = sessions.iter().map(|session| session.first).collect::<Vec<_>>();
    let mut total = sessions.iter().map(|session| session.total).collect::<Vec<_>>();
    first.sort();
    total.sort();
    let audio = sessions.iter().map(|session| session.bytes).sum::<usize>() as f64 / 48_000.0;
    eprintln!(
        "{label:>4} {streams:>2} streams: first audio p50 {:>6.0} ms, p95 {:>6.0} ms; complete p50 {:>6.0} ms; {audio:>6.1} s of audio in {:>5.2} s = {:>6.0}x real time",
        percentile(&first, 0.5).as_secs_f64() * 1e3,
        percentile(&first, 0.95).as_secs_f64() * 1e3,
        percentile(&total, 0.5).as_secs_f64() * 1e3,
        wall.as_secs_f64(),
        audio / wall.as_secs_f64()
    );
}
