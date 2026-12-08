use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::StreamParams;
use crate::audio::AudioFormat;
use crate::{AlignmentType, Error, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Auto,
    Cpu,
    Cuda(u32),
}

impl Serialize for Device {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Cpu => serializer.serialize_str("cpu"),
            Self::Cuda(index) => serializer.serialize_str(&format!("cuda:{index}")),
        }
    }
}

impl<'de> Deserialize<'de> for Device {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        match value.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            _ => value
                .strip_prefix("cuda:")
                .ok_or_else(|| D::Error::custom("device must be auto, cpu, or cuda:N"))?
                .parse()
                .map(Self::Cuda)
                .map_err(|_| D::Error::custom("CUDA device index must be an integer")),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub id: String,
    pub model: String,
    pub path: PathBuf,
    pub device: Device,
    pub max_batch: usize,
    /// Streams the model serves at once; beyond it, a new stream is refused as busy rather
    /// than queued, so a client can retry elsewhere.
    pub max_streams: usize,
    pub settings: serde_json::Value,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        if self.id.is_empty()
            || self.model.is_empty()
            || self.path.as_os_str().is_empty()
            || self.max_batch == 0
            || self.max_streams == 0
            || !self.settings.is_object()
        {
            return Err(Error::Validation(format!("invalid model configuration: {}", self.id)));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineSettings {
    pub engine_timeout_ms: u64,
    pub queue_capacity: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthesisSettings {
    pub chunk_length_schedule: Vec<usize>,
    pub inactivity_timeout_ms: u64,
    pub alignment_type: AlignmentType,
}

impl SynthesisSettings {
    pub fn stream_params(&self) -> StreamParams {
        StreamParams {
            chunk_length_schedule: self.chunk_length_schedule.clone(),
            timeout: std::time::Duration::from_millis(self.inactivity_timeout_ms),
            alignment_type: self.alignment_type,
            language: None,
            model: serde_json::Value::Object(Default::default()),
        }
    }
}

/// The speech.v1 SSML gRPC service and the bounds it enforces and advertises.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrpcSettings {
    pub enabled: bool,
    pub address: SocketAddr,
    pub max_message_bytes: usize,
    /// Accumulated SSML per utterance, markup included.
    pub max_xml_bytes: usize,
    pub max_incomplete_markup_bytes: usize,
    pub max_element_depth: usize,
    /// Encoded output waiting for a slow client; exceeding it fails the RPC.
    pub max_output_bytes: usize,
    /// Longest wait for the next input event before an incremental stream is finished.
    pub idle_timeout_ms: u64,
}

/// Model lifecycle endpoints. They have no authentication, so bind them to a private address.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminSettings {
    pub enabled: bool,
    pub address: SocketAddr,
    /// How long unload and reload wait for active streams before failing them.
    pub drain_timeout_ms: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSettings {
    pub enabled: bool,
    pub websocket_enabled: bool,
    pub address: SocketAddr,
    pub output_format: String,
    pub websocket_inactivity_timeout_seconds: u64,
    pub sync_alignment: bool,
    pub auto_mode: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub engine: EngineSettings,
    pub defaults: SynthesisSettings,
    pub grpc: GrpcSettings,
    pub web: WebSettings,
    pub admin: AdminSettings,
    pub models: Vec<ModelConfig>,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        let invalid_schedule = self.defaults.chunk_length_schedule.is_empty()
            || self.defaults.chunk_length_schedule.contains(&0)
            || self.defaults.chunk_length_schedule.windows(2).any(|pair| pair[0] > pair[1]);
        let invalid_model = self.models.iter().any(|model| model.validate().is_err());
        let invalid_web = self.web.websocket_enabled && !self.web.enabled
            || !(1..=180).contains(&self.web.websocket_inactivity_timeout_seconds)
            || AudioFormat::from_str(&self.web.output_format).is_err();
        let grpc = &self.grpc;
        let invalid_grpc =
            [grpc.max_message_bytes, grpc.max_xml_bytes, grpc.max_incomplete_markup_bytes, grpc.max_element_depth, grpc.max_output_bytes]
                .contains(&0)
                || grpc.idle_timeout_ms == 0;
        if self.engine.queue_capacity == 0
            || invalid_schedule
            || invalid_model
            || invalid_web
            || invalid_grpc
            || !(self.grpc.enabled || self.web.enabled)
        {
            return Err(Error::Validation("invalid server configuration".into()));
        }
        Ok(())
    }
}
