use prost_types::value::Kind;
use serde_json::{Value, json};

use super::pb;
use super::elements::elements;
use super::setup::{MODEL_SETTINGS, Setup, native};
use crate::GrpcSettings;


/// Describes what this server does for the proposed configuration, in the protocol's
/// capability manifest format.
pub(super) fn capabilities(setup: &Setup, settings: &GrpcSettings) -> pb::Capabilities {
    let mut features = native(&setup.resolution)
        .into_iter()
        .map(|id| pb::Feature { id: id.into(), implementation: "native".into(), detail: String::new() })
        .collect::<Vec<_>>();
    features.push(pb::Feature {
        id: "annotation.character".into(),
        implementation: "approximate".into(),
        detail: "character times are interpolated within predicted word durations".into(),
    });
    let constraints = json!({
        "schema_version": "urn:speech:capabilities:1",
        "unary": true,
        "server_stream": true,
        "incremental": true,
        "ssml": elements(setup),
        "limits": {
            "message_bytes": settings.max_message_bytes,
            "xml_bytes": settings.max_xml_bytes,
            "unrendered_text_bytes": settings.max_xml_bytes,
            "incomplete_markup_bytes": settings.max_incomplete_markup_bytes,
            "element_depth": settings.max_element_depth,
            "reference_bytes": 1,
            "output_buffer_bytes": settings.max_output_bytes,
            "idle_timeout_ms": settings.idle_timeout_ms,
        },
        "extensions": {MODEL_SETTINGS: {}},
        "update": {"schema": false, "boundary": "next_uncommitted", "evidence": []},
        "clear_pending": {"supported": false, "evidence": [], "source_ranges_complete": false},
        "audio_framings": ["byte_stream"],
        "annotation_origins": ["utterance"],
        "completion_evidence": ["generated"],
    });
    let Kind::StructValue(constraints) = value(constraints).kind.expect("converted values have a kind") else {
        unreachable!("constraints are a JSON object")
    };
    pb::Capabilities { revision: "1".into(), features, constraints: Some(constraints) }
}

fn value(json: Value) -> prost_types::Value {
    let kind = match json {
        Value::Null => Kind::NullValue(0),
        Value::Bool(value) => Kind::BoolValue(value),
        Value::Number(number) => Kind::NumberValue(number.as_f64().expect("JSON numbers are finite")),
        Value::String(value) => Kind::StringValue(value),
        Value::Array(items) => Kind::ListValue(prost_types::ListValue { values: items.into_iter().map(value).collect() }),
        Value::Object(fields) => {
            Kind::StructValue(prost_types::Struct { fields: fields.into_iter().map(|(key, item)| (key, value(item))).collect() })
        }
    };
    prost_types::Value { kind: Some(kind) }
}
