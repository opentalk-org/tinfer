use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;

use tinfer::{AdminSettings, AlignmentType, CacheSettings, Config, Device, EngineSettings, GrpcSettings, MetricsSettings, ModelConfig, SynthesisSettings, WebSettings};

pub fn stub_model() -> ModelConfig {
    ModelConfig {
        id: "stub".into(),
        model: "stub".into(),
        path: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/artifacts/stub"),
        device: Device::Cpu,
        max_batch: 4,
        max_streams: 64,
        settings: serde_json::json!({}),
        voice_tool: Vec::new(),
    }
}

pub fn config(models: Vec<ModelConfig>) -> Config {
    let localhost = IpAddr::V4(Ipv4Addr::LOCALHOST);
    Config {
        engine: EngineSettings { engine_timeout_ms: 0, queue_capacity: 64, shutdown_grace_ms: 1_000 },
        defaults: SynthesisSettings {
            inactivity_timeout_ms: 80,
            alignment_type: AlignmentType::Word,
        },
        grpc: GrpcSettings {
            enabled: true,
            address: SocketAddr::new(localhost, 0),
            max_message_bytes: 1 << 20,
            max_xml_bytes: 1 << 20,
            max_incomplete_markup_bytes: 1 << 12,
            max_element_depth: 32,
            max_output_bytes: 1 << 22,
            idle_timeout_ms: 5_000,
            max_connection_age_ms: 600_000,
        },
        web: web_settings(SocketAddr::new(localhost, 0)),
        admin: AdminSettings { enabled: true, address: SocketAddr::new(localhost, 0), drain_timeout_ms: 1_000 },
        metrics: MetricsSettings { enabled: false, address: SocketAddr::new(localhost, 0) },
        cache: CacheSettings { enabled: false, max_bytes: 1 << 20 },
        models,
    }
}

pub fn web_settings(address: SocketAddr) -> WebSettings {
    WebSettings {
        enabled: true,
        websocket_enabled: true,
        address,
        output_format: "mp3_44100_128".into(),
        websocket_inactivity_timeout_seconds: 20,
        sync_alignment: false,
        auto_mode: false,
    }
}
