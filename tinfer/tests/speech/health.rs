use std::fs;
use std::time::Duration;

use tinfer::ModelConfig;
use tonic::transport::Channel;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;

use crate::common;
use crate::support::Server;

/// Waits for the health service to report `wanted`, which follows a model within a few seconds.
async fn reports(health: &mut HealthClient<Channel>, wanted: ServingStatus) -> bool {
    for _ in 0..40 {
        let status = health.check(HealthCheckRequest { service: String::new() }).await.unwrap().into_inner().status;
        if status == wanted as i32 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    false
}

#[tokio::test]
async fn the_health_service_follows_whether_the_model_can_render() {
    let folder = std::env::temp_dir().join(format!("tinfer-health-{}", std::process::id()));
    fs::create_dir_all(&folder).unwrap();
    fs::copy(common::stub_model().path.join("manifest.toml"), folder.join("manifest.toml")).unwrap();
    let server = Server::with(common::config(vec![ModelConfig { path: folder.clone(), ..common::stub_model() }])).await;
    let mut health = HealthClient::new(server.channel.clone());
    assert!(reports(&mut health, ServingStatus::Serving).await);

    fs::write(folder.join("unhealthy"), "").unwrap();
    assert!(reports(&mut health, ServingStatus::NotServing).await);

    fs::remove_file(folder.join("unhealthy")).unwrap();
    assert!(reports(&mut health, ServingStatus::Serving).await);

    server.stop().await;
    fs::remove_dir_all(folder).unwrap();
}
