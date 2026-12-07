use std::net::SocketAddr;
use std::time::Duration;

use tokio::sync::{Mutex, watch};

use crate::{AdminSettings, AsyncEngine, Error, Result};

struct Running {
    shutdown: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

/// Serves model lifecycle endpoints on their own address, apart from the public frontends.
pub struct AdminServer {
    engine: AsyncEngine,
    settings: AdminSettings,
    running: Mutex<Option<Running>>,
}

impl AdminServer {
    pub fn new(engine: AsyncEngine, settings: AdminSettings) -> Self {
        Self { engine, settings, running: Mutex::new(None) }
    }

    pub async fn start(&self) -> Result<SocketAddr> {
        let mut running = self.running.lock().await;
        assert!(running.is_none(), "admin server is already running");
        let listener = tokio::net::TcpListener::bind(self.settings.address).await.map_err(io_error)?;
        let address = listener.local_addr().map_err(io_error)?;
        let (shutdown, mut stop) = watch::channel(false);
        let app = super::router(self.engine.clone(), Duration::from_millis(self.settings.drain_timeout_ms));
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stop.wait_for(|stop| *stop).await;
                })
                .await;
        });
        *running = Some(Running { shutdown, task });
        Ok(address)
    }

    /// Admin requests may wait on long drains, so stopping aborts them instead of waiting.
    pub async fn stop(&self) {
        let Some(running) = self.running.lock().await.take() else { return };
        let _ = running.shutdown.send(true);
        running.task.abort();
    }
}

fn io_error(error: std::io::Error) -> Error {
    Error::Inference(error.to_string())
}
