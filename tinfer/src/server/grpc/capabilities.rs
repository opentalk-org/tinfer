use prost_types::value::Kind;
use serde_json::{Value, json};

use super::pb;
use super::setup::{FEATURES, PROVIDER, Setup};
use crate::GrpcSettings;

const XML_ID: &str = "{http://www.w3.org/XML/1998/namespace}id";
const XML_LANG: &str = "{http://www.w3.org/XML/1998/namespace}lang";

/// Describes what this server does for the proposed configuration, in the protocol's
/// capability manifest format.
pub(super) fn capabilities(setup: &Setup, settings: &GrpcSettings) -> pb::Capabilities {
    let mut features = FEATURES
        .iter()
        .map(|id| pb::Feature { id: (*id).into(), implementation: "native".into(), detail: String::new() })
        .collect::<Vec<_>>();
    features.push(pb::Feature {
        id: "annotation.character".into(),
        implementation: "approximate".into(),
        detail: "character times are interpolated within predicted word durations".into(),
    });
    let voices = setup.speakers.keys().cloned().chain(setup.voices.iter().map(|voice| format!("{PROVIDER}{voice}"))).collect::<Vec<_>>();
    let constraints = json!({
        "schema_version": "urn:speech:capabilities:1",
        "unary": true,
        "server_stream": true,
        "incremental": true,
        "ssml": [
            element("speak", json!({"version": {"const": "1.1"}, XML_LANG: {"type": "string"}}), &["version", XML_LANG], "mixed"),
            element("p", json!({}), &[], "mixed"),
            element("s", json!({}), &[], "mixed"),
            element("voice", json!({"name": {"enum": voices}}), &["name"], "mixed"),
            element("lang", json!({XML_LANG: {"type": "string"}}), &[XML_LANG], "mixed"),
            element("break", json!({"time": {"type": "string", "pattern": "^[0-9]+(\\.[0-9]+)?(ms|s)$"}}), &["time"], "empty"),
            element("mark", json!({"name": {"type": "string", "minLength": 1}}), &["name"], "empty"),
        ],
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
        "extensions": {},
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

fn element(local: &str, mut attributes: Value, required: &[&str], content: &str) -> Value {
    attributes[XML_ID] = json!({"type": "string"});
    json!({
        "element": format!("{{http://www.w3.org/2001/10/synthesis}}{local}"),
        "attributes": attributes,
        "required_attributes": required,
        "content": content,
        "buffering": "stream",
        "when": true,
        "feature": format!("ssml.{local}"),
    })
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
