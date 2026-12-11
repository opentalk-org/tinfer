use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use tinfer::server::{AdminServer, GrpcServer, HealthState, WebConfig, WebServer};
use tinfer::{AsyncEngine, Config, Engine};
use tokio::signal::unix::{SignalKind, signal};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _log = tinfer::init_log();
    let path = std::env::args_os().nth(1).ok_or("usage: tinfer CONFIG.yaml")?;
    let started = Instant::now();
    tracing::info!(service.name = "tinfer", service.version = env!("CARGO_PKG_VERSION"), config = %path.to_string_lossy(), "Starting");
    let config: Config = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
    let engine = Engine::new(config.clone())?;
    for model in engine.instances()?.into_iter().map(|instance| instance.config.id).collect::<BTreeSet<_>>() {
        let voices = engine.get_voice_ids(&model)?;
        tracing::info!(tts.model = model, tts.voices = voices.join(","), tts.voice_count = voices.len(), "Model loaded");
    }
    let async_engine = AsyncEngine::new(engine.clone());
    let health = std::sync::Arc::new(HealthState::new());
    let grace = Duration::from_millis(config.engine.shutdown_grace_ms);
    let grpc = config.grpc.enabled.then(|| GrpcServer::new(async_engine.clone(), health.clone(), config.grpc.clone(), grace));
    let admin = config.admin.enabled.then(|| AdminServer::new(async_engine.clone(), config.admin.clone()));
    let web =
        config.web.enabled.then(|| WebServer::new(async_engine, health.clone(), WebConfig { settings: config.web.clone(), shutdown_grace: grace }));
    if let Some(server) = &admin {
        server.start().await?;
        tracing::info!(address = %config.admin.address, "Started admin server");
    }
    if let Some(server) = &grpc {
        server.start().await?;
        tracing::info!(address = %config.grpc.address, "Started gRPC server");
    }
    if let Some(server) = &web {
        server.start().await?;
        tracing::info!(address = %config.web.address, "Started web server");
    }
    if config.metrics.enabled {
        tinfer::serve_metrics(config.metrics.address).await?;
        tracing::info!(address = %config.metrics.address, "Started metrics server");
    }
    tokio::spawn(tinfer::watch_folders(engine.clone()));
    tracing::info!(startup_ms = started.elapsed().as_millis() as u64, "Ready");
    // A container runtime stops a process with SIGTERM, a terminal with SIGINT.
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        interrupt = tokio::signal::ctrl_c() => interrupt?,
        _ = terminate.recv() => {}
    }
    tracing::info!(open_streams = health.active_admissions(), grace_ms = config.engine.shutdown_grace_ms, "Draining");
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
    tracing::info!(cut_off_streams = health.active_admissions(), "Shutdown complete");
    Ok(())
}
