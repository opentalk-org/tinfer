use prost_types::value::Kind;
use serde_json::{Value, json};

use super::pb;
use super::setup::{FEATURES, PROVIDER, Setup};
use crate::GrpcSettings;

const SSML: &str = "http://www.w3.org/2001/10/synthesis";
const TTS: &str = "urn:speech:tts:1";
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
    let speakers = setup.speakers.keys().collect::<Vec<_>>();
    let language = json!({"type": "string", "not": {"const": "und"}});
    let time = json!({"type": "string", "pattern": "^[0-9]+(\\.[0-9]+)?(ms|s)$"});
    let constraints = json!({
        "schema_version": "urn:speech:capabilities:1",
        "unary": true,
        "server_stream": true,
        "incremental": true,
        "ssml": [
            ssml("speak", json!({"version": {"const": "1.1"}, XML_LANG: language.clone()}), &["version", XML_LANG], "mixed"),
            ssml("p", json!({}), &[], "mixed"),
            ssml("s", json!({}), &[], "mixed"),
            ssml("voice", json!({"name": {"enum": voices}}), &["name"], "mixed"),
            ssml("lang", json!({XML_LANG: language}), &[XML_LANG], "mixed"),
            ssml("break", json!({"time": time}), &["time"], "empty"),
            ssml("mark", json!({"name": {"type": "string", "minLength": 1}}), &["name"], "empty"),
            element(SSML, "sub", json!({"alias": {"type": "string"}}), &["alias"], "text", "element", "ssml.sub"),
            element(TTS, "turn", json!({"speaker": {"enum": speakers}}), &["speaker"], "mixed", "stream", "tts.turn"),
            element(TTS, "pause", json!({"min": time, "max": time}), &["min", "max"], "empty", "stream", "tts.pause"),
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

/// A streamed standard element whose feature is named after it.
fn ssml(local: &str, attributes: Value, required: &[&str], content: &str) -> Value {
    element(SSML, local, attributes, required, content, "stream", &format!("ssml.{local}"))
}

fn element(namespace: &str, local: &str, mut attributes: Value, required: &[&str], content: &str, buffering: &str, feature: &str) -> Value {
    attributes[XML_ID] = json!({"type": "string"});
    json!({
        "element": format!("{{{namespace}}}{local}"),
        "attributes": attributes,
        "required_attributes": required,
        "content": content,
        "buffering": buffering,
        "when": true,
        "feature": feature,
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
