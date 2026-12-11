use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use tokio::net::TcpStream;
use tokio::sync::{Mutex, watch};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::TcpListenerStream;
use tonic_health::ServingStatus;
use tonic_health::server::HealthReporter;

use super::super::health::{HealthState, ServingState};
use super::pb;
use super::service::Speech;
use crate::{AsyncEngine, Error, GrpcSettings, Result};

struct Running {
    shutdown: watch::Sender<bool>,
    done: watch::Receiver<bool>,
    abort: tokio::task::AbortHandle,
    reporter: HealthReporter,
}

/// Serves the speech.v1 SSML protocol and standard gRPC health.
pub struct GrpcServer {
    engine: AsyncEngine,
    health: Arc<HealthState>,
    settings: GrpcSettings,
    shutdown_grace: Duration,
    running: Mutex<Option<Running>>,
}

impl GrpcServer {
    pub fn new(engine: AsyncEngine, health: Arc<HealthState>, settings: GrpcSettings, shutdown_grace: Duration) -> Self {
        Self { engine, health, settings, shutdown_grace, running: Mutex::new(None) }
    }

    pub async fn start(&self) -> Result<SocketAddr> {
        let mut running = self.running.lock().await;
        assert!(running.is_none(), "gRPC server is already running");
        let listener = tokio::net::TcpListener::bind(self.settings.address).await.map_err(|error| Error::Inference(error.to_string()))?;
        let address = listener.local_addr().map_err(|error| Error::Inference(error.to_string()))?;
        let (shutdown, mut stop) = watch::channel(false);
        let (finished, done) = watch::channel(false);
        let (reporter, health_service) = tonic_health::server::health_reporter();
        let age = Duration::from_millis(self.settings.max_connection_age_ms);
        let service = Speech {
            engine: self.engine.clone(),
            health: self.health.clone(),
            settings: self.settings.clone(),
            generations: AtomicU64::new(1),
        };
        let service =
            pb::speech_service_server::SpeechServiceServer::new(service).max_decoding_message_size(self.settings.max_message_bytes);
        let task = tokio::spawn(async move {
            let result = tonic::transport::Server::builder()
                .max_connection_age(age)
                .http2_keepalive_interval(Some(KEEPALIVE_EVERY))
                .http2_keepalive_timeout(Some(KEEPALIVE_WAIT))
                .add_service(health_service)
                .add_service(service)
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener).map(nodelay), async move {
                    let _ = stop.wait_for(|stop| *stop).await;
                })
                .await;
            let _ = finished.send(true);
            result
        });
        tokio::spawn(watch_models(self.engine.clone(), reporter.clone(), shutdown.subscribe()));
        *running = Some(Running { shutdown, done, abort: task.abort_handle(), reporter });
        self.health.set(ServingState::Ready);
        Ok(address)
    }

    pub async fn stop(&self) -> Result<()> {
        let running = self.running.lock().await.take();
        let Some(mut running) = running else {
            self.health.set(ServingState::Stopped);
            return Ok(());
        };
        running.reporter.set_service_status("", ServingStatus::NotServing).await;
        self.health.set(ServingState::Draining);
        // The transport stops taking connections and tells each client to open its next stream
        // elsewhere, while the streams that are open run on to their end.
        let _ = running.shutdown.send(true);
        let deadline = tokio::time::Instant::now() + self.shutdown_grace;
        let drained = tokio::time::timeout_at(deadline, self.health.drained()).await.is_ok();
        let mut done = running.done;
        let completed = drained && tokio::time::timeout_at(deadline, done.wait_for(|done| *done)).await.is_ok();
        if !completed {
            running.abort.abort();
        }
        self.health.set(ServingState::Stopped);
        Ok(())
    }
}

/// How often a connection is pinged and how long its answer may take. A client that is gone
/// without closing, as behind a network that dropped, would otherwise keep its streams open
/// until each ran into its own timeout.
const KEEPALIVE_EVERY: Duration = Duration::from_secs(20);
const KEEPALIVE_WAIT: Duration = Duration::from_secs(10);

/// How often the health service asks the models whether they can render.
const HEALTH_EVERY: Duration = Duration::from_secs(2);

/// Reports the service as not serving while a model cannot render, so that a probe of the
/// gRPC health service takes the server out of service, and logs each change once.
async fn watch_models(engine: AsyncEngine, mut reporter: HealthReporter, mut stop: watch::Receiver<bool>) {
    let mut healthy = true;
    // The first look comes before the first wait: a server that starts with no model is
    // not reported as serving for its first seconds.
    loop {
        let health = engine.ready().await;
        match (&health, healthy) {
            (Err(error), true) => {
                tracing::error!(error.message = %error, "Model unhealthy");
                reporter.set_service_status("", ServingStatus::NotServing).await;
            }
            (Ok(()), false) => {
                tracing::info!("Model healthy");
                reporter.set_service_status("", ServingStatus::Serving).await;
            }
            _ => {}
        }
        healthy = health.is_ok();
        if tokio::time::timeout(HEALTH_EVERY, stop.wait_for(|stop| *stop)).await.is_ok() {
            break;
        }
    }
}

/// Audio goes out in small messages as it renders: Nagle's algorithm would hold each one for
/// the client's delayed ACK, up to 40 ms.
fn nodelay(stream: std::io::Result<TcpStream>) -> std::io::Result<TcpStream> {
    let stream = stream?;
    stream.set_nodelay(true)?;
    Ok(stream)
}
