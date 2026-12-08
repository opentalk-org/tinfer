use prost_types::value::Kind;
use serde_json::{Value, json};

use super::pb;
use super::setup::{PROVIDER, Setup, native};
use crate::GrpcSettings;
use crate::markup::Feature;

const SSML: &str = "http://www.w3.org/2001/10/synthesis";
const TTS: &str = "urn:speech:tts:1";
const XML_ID: &str = "{http://www.w3.org/XML/1998/namespace}id";
const XML_LANG: &str = "{http://www.w3.org/XML/1998/namespace}lang";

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
    let voices = setup.speakers.keys().cloned().chain(setup.voices.iter().map(|voice| format!("{PROVIDER}{voice}"))).collect::<Vec<_>>();
    let speakers = setup.speakers.keys().collect::<Vec<_>>();
    let language = match setup.resolution.handling(Feature::LanguageDetection) {
        Some(_) => json!({"type": "string"}),
        None => json!({"type": "string", "not": {"const": "und"}}),
    };
    let time = json!({"type": "string", "pattern": "^[0-9]+(\\.[0-9]+)?(ms|s)$"});
    // Document structure always parses; other elements appear only when their feature renders.
    let elements = [
        (None, ssml("speak", json!({"version": {"const": "1.1"}, XML_LANG: language.clone()}), &["version", XML_LANG], "mixed")),
        (None, ssml("p", json!({}), &[], "mixed")),
        (None, ssml("s", json!({}), &[], "mixed")),
        (Some(Feature::Voice), ssml("voice", json!({"name": {"enum": voices}}), &["name"], "mixed")),
        (Some(Feature::Voice), element(TTS, "turn", json!({"speaker": {"enum": speakers}}), &["speaker"], "mixed", "stream", "tts.turn")),
        (Some(Feature::Language), ssml("lang", json!({XML_LANG: language}), &[XML_LANG], "mixed")),
        (
            Some(Feature::Style),
            element(
                TTS,
                "style",
                json!({"name": {"enum": setup.resolution.styles()}, "strength": {"type": "number", "minimum": 0, "maximum": 1}}),
                &["name"],
                "mixed",
                "element",
                "tts.style",
            ),
        ),
        (Some(Feature::Action), element(TTS, "do", json!({"kind": {"enum": setup.resolution.actions()}}), &["kind"], "empty", "stream", "tts.do")),
        (Some(Feature::Break), ssml("break", json!({"time": time}), &["time"], "empty")),
        (Some(Feature::Pause), element(TTS, "pause", json!({"min": time, "max": time}), &["min", "max"], "empty", "stream", "tts.pause")),
        (Some(Feature::Mark), ssml("mark", json!({"name": {"type": "string", "minLength": 1}}), &["name"], "empty")),
        (
            Some(Feature::Substitution),
            element(SSML, "sub", json!({"alias": {"type": "string"}}), &["alias"], "text", "element", "ssml.sub"),
        ),
    ];
    let elements = elements
        .into_iter()
        .filter(|(feature, _)| feature.is_none_or(|feature| setup.resolution.handling(feature).is_some()))
        .map(|(_, element)| element)
        .collect::<Vec<_>>();
    let constraints = json!({
        "schema_version": "urn:speech:capabilities:1",
        "unary": true,
        "server_stream": true,
        "incremental": true,
        "ssml": elements,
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
