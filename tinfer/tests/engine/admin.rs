use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use reqwest::{Client, StatusCode};
use serde_json::Value;
use tinfer::server::AdminServer;
use tinfer::{AdminSettings, AsyncEngine, Engine};

use crate::common;

#[tokio::test]
async fn admin_endpoints_load_reload_and_unload_models() {
    let engine = Engine::new(common::config(vec![common::stub_model()])).unwrap();
    let settings = AdminSettings { enabled: true, address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0), drain_timeout_ms: 1_000 };
    let server = AdminServer::new(AsyncEngine::new(engine.clone()), settings);
    let address = server.start().await.unwrap();
    let client = Client::new();
    let url = |path: &str| format!("http://{address}{path}");

    let listed = client.get(url("/admin/models")).send().await.unwrap().json::<Value>().await.unwrap();
    assert_eq!(listed[0]["config"]["id"], "stub");
    assert_eq!(listed[0]["state"], "ready");

    let mut other = serde_json::to_value(common::stub_model()).unwrap();
    other["id"] = "other".into();
    let created = client.post(url("/admin/models")).json(&other).send().await.unwrap();
    assert_eq!(created.status(), StatusCode::CREATED);
    let duplicate = client.post(url("/admin/models")).json(&other).send().await.unwrap();
    assert_eq!(duplicate.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let reloaded = client.post(url("/admin/models/stub/reload")).send().await.unwrap();
    assert_eq!(reloaded.status(), StatusCode::OK);
    let instances = reloaded.json::<Value>().await.unwrap();
    assert_eq!(instances.as_array().unwrap().len(), 1);
    assert_ne!(instances[0]["instance"], listed[0]["instance"]);

    let removed = client.delete(url("/admin/models/other?drain_timeout_ms=0")).send().await.unwrap();
    assert_eq!(removed.status(), StatusCode::NO_CONTENT);
    assert_eq!(client.get(url("/admin/models/other")).send().await.unwrap().status(), StatusCode::NOT_FOUND);

    server.stop().await;
    engine.stop().unwrap();
}

#[tokio::test]
async fn a_model_that_takes_no_adapters_lists_none_and_refuses_one() {
    let engine = Engine::new(common::config(vec![common::stub_model()])).unwrap();
    let settings = AdminSettings { enabled: true, address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0), drain_timeout_ms: 1_000 };
    let server = AdminServer::new(AsyncEngine::new(engine.clone()), settings);
    let address = server.start().await.unwrap();
    let client = Client::new();
    let url = |path: &str| format!("http://{address}{path}");

    let listed = client.get(url("/admin/models/stub/adapters")).send().await.unwrap();
    assert_eq!(listed.status(), StatusCode::OK);
    assert_eq!(listed.json::<Value>().await.unwrap(), serde_json::json!([]));
    assert_eq!(client.get(url("/admin/models/missing/adapters")).send().await.unwrap().status(), StatusCode::NOT_FOUND);

    let added = client.post(url("/admin/models/stub/adapters/warm")).body(vec![1u8; 16]).send().await.unwrap();
    assert_eq!(added.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let empty = client.post(url("/admin/models/stub/adapters/warm")).send().await.unwrap();
    assert_eq!(empty.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let voiced = client.post(url("/admin/models/stub/adapters/warm/voices/maria")).body(vec![1u8; 16]).send().await.unwrap();
    assert_eq!(voiced.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(client.delete(url("/admin/models/stub/adapters/warm")).send().await.unwrap().status(), StatusCode::UNPROCESSABLE_ENTITY);

    server.stop().await;
    engine.stop().unwrap();
}
