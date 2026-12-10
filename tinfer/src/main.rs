use std::time::Duration;

use tinfer::server::{AdminServer, GrpcServer, HealthState, WebConfig, WebServer};
use tinfer::{AsyncEngine, Config, Engine};
use tokio::signal::unix::{SignalKind, signal};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _log = tinfer::init_log();
    let path = std::env::args_os().nth(1).ok_or("usage: tinfer CONFIG.yaml")?;
    let config: Config = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
    let engine = Engine::new(config.clone())?;
    let async_engine = AsyncEngine::new(engine.clone());
    let health = std::sync::Arc::new(HealthState::new());
    let grace = Duration::from_millis(config.engine.shutdown_grace_ms);
    let grpc = config.grpc.enabled.then(|| GrpcServer::new(async_engine.clone(), health.clone(), config.grpc.clone(), grace));
    let admin = config.admin.enabled.then(|| AdminServer::new(async_engine.clone(), config.admin.clone()));
    let web =
        config.web.enabled.then(|| WebServer::new(async_engine, health, WebConfig { settings: config.web.clone(), shutdown_grace: grace }));
    if let Some(server) = &admin {
        server.start().await?;
    }
    if let Some(server) = &grpc {
        server.start().await?;
    }
    if let Some(server) = &web {
        server.start().await?;
    }
    // A container runtime stops a process with SIGTERM, a terminal with SIGINT.
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        interrupt = tokio::signal::ctrl_c() => interrupt?,
        _ = terminate.recv() => {}
    }
    if let Some(server) = &admin {
        server.stop().await;
    }
    // Both servers drain at once: one after the other would wait the grace period twice.
    let web = async {
        match &web {
            Some(server) => server.stop().await,
            None => Ok(()),
        }
    };
    let grpc = async {
        match &grpc {
            Some(server) => server.stop().await,
            None => Ok(()),
        }
    };
    let (web, grpc) = tokio::join!(web, grpc);
    web?;
    grpc?;
    engine.stop()?;
    Ok(())
}
