//! The SSML this server renders for a configuration, in the capability manifest's form: every
//! element with every attribute it accepts, each attribute as a JSON Schema of its value. A
//! client can complete and check a document from this list alone.

use serde_json::{Map, Value, json};

use super::setup::{PROVIDER, Setup};
use crate::markup::Feature;

const SSML: &str = "http://www.w3.org/2001/10/synthesis";
const TTS: &str = "urn:speech:tts:1";
const XML_ID: &str = "{http://www.w3.org/XML/1998/namespace}id";
const XML_LANG: &str = "{http://www.w3.org/XML/1998/namespace}lang";

/// An attribute: its manifest name, the schema of its value, whether the element needs it,
/// and the feature it takes when that is not the element's own.
struct Attribute {
    name: &'static str,
    schema: Value,
    required: bool,
    feature: Option<Feature>,
}

fn required(name: &'static str, schema: Value) -> Attribute {
    Attribute { name, schema, required: true, feature: None }
}

fn optional(name: &'static str, schema: Value) -> Attribute {
    Attribute { name, schema, required: false, feature: None }
}

fn gated(name: &'static str, schema: Value, feature: Feature) -> Attribute {
    Attribute { name, schema, required: false, feature: Some(feature) }
}

struct Element {
    namespace: &'static str,
    local: &'static str,
    feature: &'static str,
    /// It appears when one of these renders; always when there is none.
    when: Vec<Feature>,
    content: &'static str,
    /// `element` when its content is held until it closes, `stream` when it renders as it comes.
    buffering: &'static str,
    attributes: Vec<Attribute>,
    /// Attributes of which it needs at least one.
    any_of: &'static [&'static str],
}

fn pattern(pattern: &str) -> Value {
    json!({"type": "string", "pattern": pattern})
}

fn listed<T: serde::Serialize>(values: T) -> Value {
    json!({"enum": values})
}

fn text() -> Value {
    json!({"type": "string", "minLength": 1})
}

/// Matches the tags the model speaks, as the server matches them: without regard to case,
/// and a model language without a region serves every region of it.
fn language(setup: &Setup) -> Value {
    let insensitive = |language: &str| {
        let class = |character: char| match character.is_ascii_alphabetic() {
            true => format!("[{}{}]", character.to_ascii_lowercase(), character.to_ascii_uppercase()),
            false => character.to_string(),
        };
        language.chars().map(class).collect::<String>()
    };
    let tags = setup.resolution.languages().iter().map(|language| match language.contains('-') {
        true => insensitive(language),
        false => format!("{}(-[A-Za-z0-9]{{1,8}})*", insensitive(language)),
    });
    let detect = setup.resolution.handling(Feature::LanguageDetection).map(|_| "und".to_owned());
    pattern(&format!("^({})$", tags.chain(detect).collect::<Vec<_>>().join("|")))
}

fn all(setup: &Setup) -> Vec<Element> {
    let time = || pattern("^[0-9]+(\\.[0-9]+)?(ms|s)$");
    let fraction = || pattern("^(0(\\.[0-9]+)?|1(\\.0+)?)$");
    let voices = setup.speakers.keys().cloned().chain(setup.voices.iter().map(|voice| format!("{PROVIDER}{voice}"))).collect::<Vec<_>>();
    let speakers = setup.speakers.keys().collect::<Vec<_>>();
    let element = |namespace, local, feature, when: &[Feature], content, attributes| Element {
        namespace,
        local,
        feature,
        when: when.to_vec(),
        content,
        buffering: "stream",
        attributes,
        any_of: &[],
    };
    let prosody = vec![
        gated("rate", pattern("^(default|[0-9]+(\\.[0-9]+)?%)$"), Feature::Rate),
        gated("pitch", pattern("^(default|[+-][0-9]+(\\.[0-9]+)?st)$"), Feature::Pitch),
        gated("volume", pattern("^(default|silent|[+-][0-9]+(\\.[0-9]+)?dB)$"), Feature::Volume),
        gated("duration", time(), Feature::Duration),
        gated("{urn:speech:tts:1}tolerance", time(), Feature::Duration),
    ];
    let normalize = vec![
        optional("mode", listed(["auto", "verbatim"])),
        optional("profile", text()),
        optional("locale", language(setup)),
        optional("date-order", listed(["dmy", "mdy", "ymd"])),
        optional("time-zone", text()),
        optional("reference-date", pattern("^[0-9]{4}-[0-9]{2}-[0-9]{2}$")),
    ];
    vec![
        element(SSML, "speak", "ssml.speak", &[], "mixed", vec![required("version", json!({"const": "1.1"})), required(XML_LANG, language(setup))]),
        element(SSML, "p", "ssml.p", &[], "mixed", vec![]),
        element(SSML, "s", "ssml.s", &[], "mixed", vec![]),
        element(SSML, "voice", "ssml.voice", &[Feature::Voice], "mixed", vec![
            required("name", listed(voices)),
            gated("{urn:speech:tts:1}stability", fraction(), Feature::Stability),
        ]),
        element(TTS, "turn", "tts.turn", &[Feature::Voice], "mixed", vec![required("speaker", listed(speakers))]),
        element(SSML, "lang", "ssml.lang", &[Feature::Language], "mixed", vec![required(XML_LANG, language(setup))]),
        Element {
            any_of: &["rate", "pitch", "volume", "duration"],
            ..element(SSML, "prosody", "ssml.prosody", &[Feature::Rate, Feature::Pitch, Feature::Volume, Feature::Duration], "mixed", prosody)
        },
        element(SSML, "emphasis", "ssml.emphasis", &[Feature::Emphasis], "mixed", vec![optional("level", listed(["strong", "moderate", "none", "reduced"]))]),
        element(TTS, "style", "tts.style", &[Feature::Style], "mixed", vec![required("name", listed(setup.resolution.styles())), optional("strength", fraction())]),
        element(TTS, "do", "tts.do", &[Feature::Action], "empty", vec![required("kind", listed(setup.resolution.actions()))]),
        element(SSML, "break", "ssml.break", &[Feature::Break, Feature::BreakStrength], "empty", vec![
            gated("time", time(), Feature::Break),
            gated("strength", listed(["none", "x-weak", "weak", "medium", "strong", "x-strong"]), Feature::BreakStrength),
        ]),
        element(TTS, "pause", "tts.pause", &[Feature::Pause], "empty", vec![required("min", time()), required("max", time())]),
        element(SSML, "mark", "ssml.mark", &[Feature::Mark], "empty", vec![required("name", text())]),
        Element { buffering: "element", ..element(SSML, "sub", "ssml.sub", &[Feature::Substitution], "text", vec![required("alias", json!({"type": "string"}))]) },
        element(SSML, "say-as", "ssml.say-as", &[Feature::SayAs], "text", vec![required("interpret-as", text()), optional("format", text()), optional("detail", text())]),
        element(SSML, "phoneme", "ssml.phoneme", &[Feature::Phoneme], "text", vec![required("alphabet", text()), required("ph", text())]),
        element(SSML, "lexicon", "ssml.lexicon", &[Feature::Lexicon], "empty", vec![
            required("uri", pattern("^(asset:|request:lexicon/).+$")),
            optional("type", json!({"const": "application/pls+xml"})),
            required(XML_ID, json!({"type": "string"})),
        ]),
        element(SSML, "lookup", "ssml.lexicon", &[Feature::Lexicon], "mixed", vec![required("ref", text())]),
        element(SSML, "audio", "ssml.audio", &[Feature::Audio], "empty", vec![required("src", pattern("^asset:.+$"))]),
        element(TTS, "normalize", "tts.normalize", &[Feature::Normalization], "mixed", normalize),
        element(TTS, "options", "tts.options", &[Feature::Options], "mixed", vec![required("schema", pattern("^urn:.+$")), required("value", json!({"type": "string"}))]),
        element(TTS, "native", "tts.native", &[Feature::Native], "text", vec![required("dialect", text())]),
    ]
}

/// The manifest's `ssml` list: the elements that render, each with the attributes that do.
pub(super) fn elements(setup: &Setup) -> Vec<Value> {
    let renders = |feature: Feature| setup.resolution.handling(feature).is_some();
    let shown = all(setup).into_iter().filter(|element| element.when.is_empty() || element.when.iter().any(|feature| renders(*feature)));
    shown
        .map(|element| {
            let attributes = element.attributes.into_iter().filter(|attribute| attribute.feature.is_none_or(renders)).collect::<Vec<_>>();
            let required = attributes.iter().filter(|attribute| attribute.required).map(|attribute| attribute.name).collect::<Vec<_>>();
            let any_of = element.any_of.iter().filter(|name| attributes.iter().any(|attribute| attribute.name == **name)).collect::<Vec<_>>();
            let mut schemas = Map::new();
            for attribute in attributes {
                let mut schema = attribute.schema;
                if let Some(feature) = attribute.feature {
                    schema["feature"] = json!(feature.id());
                }
                schemas.insert(attribute.name.into(), schema);
            }
            schemas.entry(XML_ID).or_insert(json!({"type": "string"}));
            json!({
                "element": format!("{{{}}}{}", element.namespace, element.local),
                "attributes": schemas,
                "required_attributes": required,
                "any_of_attributes": any_of,
                "content": element.content,
                "buffering": element.buffering,
                "when": true,
                "feature": element.feature,
            })
        })
        .collect()
}
