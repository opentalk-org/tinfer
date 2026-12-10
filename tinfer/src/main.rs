use std::time::Duration;

use tinfer::server::{AdminServer, GrpcServer, HealthState, WebConfig, WebServer};
use tinfer::{AsyncEngine, Config, Engine};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("usage: tinfer CONFIG.yaml")?;
    let config: Config = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
    let engine = Engine::new(config.clone())?;
    let async_engine = AsyncEngine::new(engine.clone());
    let health = std::sync::Arc::new(HealthState::new());
    let grpc =
        config.grpc.enabled.then(|| GrpcServer::new(async_engine.clone(), health.clone(), config.grpc.clone(), Duration::from_secs(5)));
    let admin = config.admin.enabled.then(|| AdminServer::new(async_engine.clone(), config.admin.clone()));
    let web = config
        .web
        .enabled
        .then(|| WebServer::new(async_engine, health, WebConfig { settings: config.web.clone(), shutdown_grace: Duration::from_secs(5) }));
    if let Some(server) = &admin {
        server.start().await?;
    }
    if let Some(server) = &grpc {
        server.start().await?;
    }
    if let Some(server) = &web {
        server.start().await?;
    }
    tokio::signal::ctrl_c().await?;
    if let Some(server) = &admin {
        server.stop().await;
    }
    if let Some(server) = &web {
        server.stop().await?;
    }
    if let Some(server) = &grpc {
        server.stop().await?;
    }
    engine.stop()?;
    Ok(())
}
