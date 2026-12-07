use std::sync::Arc;
use std::time::Duration;

use tinfer::server::pb::speech_service_client::SpeechServiceClient;
use tinfer::server::pb::{self, input_event, output_event};
use tinfer::server::{GrpcServer, HealthState};
use tinfer::{AsyncEngine, Config, Engine};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::Channel;
use tonic::{Status, Streaming};

use crate::common;

pub const OPEN: &str = r#"<speak xmlns="http://www.w3.org/2001/10/synthesis" xmlns:tts="urn:speech:tts:1" version="1.1" xml:lang="en-US">"#;

pub struct Server {
    pub client: SpeechServiceClient<Channel>,
    pub engine: Engine,
    server: GrpcServer,
}

impl Server {
    pub async fn start() -> Self {
        Self::with(common::config(vec![common::stub_model()])).await
    }

    pub async fn with(config: Config) -> Self {
        let engine = Engine::new(config.clone()).unwrap();
        let server = GrpcServer::new(AsyncEngine::new(engine.clone()), Arc::new(HealthState::new()), config.grpc, Duration::from_secs(1));
        let address = server.start().await.unwrap();
        let client = SpeechServiceClient::connect(format!("http://{address}")).await.unwrap();
        Self { client, engine, server }
    }

    pub async fn stop(self) {
        self.server.stop().await.unwrap();
        self.engine.stop().unwrap();
    }
}

pub fn config() -> pb::Config {
    pb::Config {
        model: "tinfer/stub".into(),
        speakers: [("quiet".to_owned(), pb::Voice { source: Some(pb::voice::Source::Id("tinfer/quiet".into())), ..Default::default() })]
            .into(),
        default_voice: Some("tinfer/default".into()),
        ..Default::default()
    }
}

pub fn document(body: &str) -> String {
    format!("{OPEN}{body}</speak>")
}

/// An incremental call fed from a channel, so tests decide when each input is sent.
pub struct Incremental {
    pub input: mpsc::Sender<pb::InputEvent>,
    sequence: u64,
    pub output: Streaming<pb::OutputEvent>,
}

impl Incremental {
    pub async fn open(server: &mut Server, config: pb::Config) -> Result<Self, Status> {
        let (input, rx) = mpsc::channel(64);
        input.send(pb::InputEvent { sequence: 1, event: Some(input_event::Event::Config(config)) }).await.unwrap();
        let output = server.client.synthesize_incremental(ReceiverStream::new(rx)).await?.into_inner();
        Ok(Self { input, sequence: 1, output })
    }

    pub async fn send(&mut self, event: input_event::Event) -> u64 {
        self.sequence += 1;
        self.input.send(pb::InputEvent { sequence: self.sequence, event: Some(event) }).await.unwrap();
        self.sequence
    }

    pub async fn chunk(&mut self, text: &str) -> u64 {
        self.send(input_event::Event::SsmlChunk(text.into())).await
    }

    pub async fn events(&mut self) -> Result<Vec<output_event::Event>, Status> {
        let mut events = Vec::new();
        while let Some(event) = self.output.message().await? {
            events.push(event.event.unwrap());
        }
        Ok(events)
    }
}

pub fn annotations(events: &[output_event::Event]) -> Vec<pb::Annotation> {
    events
        .iter()
        .filter_map(|event| if let output_event::Event::Annotations(batch) = event { Some(batch.items.clone()) } else { None })
        .flatten()
        .collect()
}

pub fn source(document: &str, range: &pb::SourceRange) -> String {
    document[range.start_utf8 as usize..range.end_utf8 as usize].to_owned()
}
