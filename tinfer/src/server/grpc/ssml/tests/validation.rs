//! Every profile value grammar and containment rule, each with a valid and an invalid case.

use super::super::Code;
use super::{OPEN, document, parse};

const VALID: [&str; 28] = [
    "<prosody rate=\"80%\" pitch=\"-2st\" volume=\"-6dB\">x</prosody>",
    "<prosody rate=\"default\" pitch=\"+1.5st\" volume=\"silent\">x</prosody>",
    "<prosody duration=\"2s\" tts:tolerance=\"0ms\">x <break time=\"1s\"/></prosody>",
    "<emphasis>x</emphasis><emphasis level=\"reduced\">y</emphasis>",
    "<break strength=\"x-weak\"/><break/><break time=\"0.5s\" strength=\"none\"/>",
    "<say-as interpret-as=\"date\" format=\"ymd\">2026-01-05</say-as>",
    "<sub alias=\"\">silent</sub><sub alias=\"x\"/>",
    "<phoneme alphabet=\"ipa\" ph=\"təˈmeɪtoʊ\">tomato</phoneme>",
    "<audio src=\"asset:door-chime-v1\"/>",
    "<voice name=\"a\" tts:stability=\"0.7\">x</voice><voice name=\"tinfer/b\" tts:stability=\"1\">y</voice>",
    "<lang xml:lang=\"und\">x</lang><lang xml:lang=\"zh-Hant-TW\">y</lang>",
    "<tts:style name=\"sad\" strength=\"0.5\">x</tts:style><tts:style prompt=\"\">y</tts:style>",
    "<tts:style reference=\"asset:take-3\" preset=\"m/p\">x</tts:style>",
    "<tts:normalize mode=\"verbatim\" locale=\"en-GB\">AB-1</tts:normalize>",
    "<tts:normalize profile=\"general/1\" date-order=\"dmy\" time-zone=\"Europe/Warsaw\" reference-date=\"2024-02-29\">x</tts:normalize>",
    "<tts:do kind=\"laugh\"/><tts:do kind=\"vocalization\" text=\"hmm\" alphabet=\"ipa\" ph=\"mː\"/>",
    "<tts:pause min=\"300ms\" max=\"0.5s\"/><tts:pause min=\"1s\" max=\"1s\"/>",
    "<tts:options schema=\"urn:speech:provider:vocu:1\" value='{\"a\":[1,2.5,{\"b\":null}],\"c\":-9007199254740991}'>x</tts:options>",
    "<tts:native dialect=\"provider/dialect@1\">&lt;tag&gt;</tts:native>",
    "<tts:turn speaker=\"alice\"><p><s>x</s></p><voice name=\"b\">y</voice></tts:turn>",
    "<voice name=\"a\"><p>x</p><tts:turn speaker=\"b\">y</tts:turn></voice>",
    "<p><tts:style name=\"calm\"><s>x</s></tts:style></p>",
    "<s xml:id=\"first\">x</s><p xml:id=\"_p.2-b\">y</p>",
    "<lookup ref=\"names\">x</lookup>",
    "<mark name=\"a\"/><mark name=\"b\"/>",
    "<prosody duration=\"1s\"><prosody pitch=\"+1st\">x</prosody></prosody>",
    "<tts:turn speaker=\"a\">x</tts:turn><tts:turn speaker=\"a\">y</tts:turn>",
    "<voice name=\"a\"/>",
];

const INVALID: [&str; 52] = [
    "<prosody rate=\"fast\">x</prosody>",
    "<prosody rate=\"0%\">x</prosody>",
    "<prosody rate=\"-10%\">x</prosody>",
    "<prosody pitch=\"2st\">x</prosody>",
    "<prosody pitch=\"+2Hz\">x</prosody>",
    "<prosody volume=\"loud\">x</prosody>",
    "<prosody volume=\"6dB\">x</prosody>",
    "<prosody>x</prosody>",
    "<prosody rate=\"80%\" duration=\"2s\">x</prosody>",
    "<prosody duration=\"0s\">x</prosody>",
    "<prosody pitch=\"+1st\" tts:tolerance=\"5ms\">x</prosody>",
    "<prosody duration=\"2s\"><prosody rate=\"90%\">x</prosody></prosody>",
    "<prosody duration=\"2s\"><voice name=\"a\"><prosody duration=\"1s\">x</prosody></voice></prosody>",
    "<emphasis level=\"loud\">x</emphasis>",
    "<break strength=\"loud\"/>",
    "<break time=\"300\"/>",
    "<break time=\".5s\"/>",
    "<break time=\"1e3ms\"/>",
    "<say-as>x</say-as>",
    "<say-as interpret-as=\"date\"><mark name=\"m\"/>x</say-as>",
    "<sub>x</sub>",
    "<phoneme alphabet=\"ipa\">x</phoneme>",
    "<audio src=\"https://example.com/a.wav\"/>",
    "<audio src=\"request:lexicon/names\"/>",
    "<voice name=\"a\" tts:stability=\"2\">x</voice>",
    "<voice name=\"a\" gender=\"female\">x</voice>",
    "<lang xml:lang=\"e\">x</lang>",
    "<lang>x</lang>",
    "<p xml:lang=\"en\">x</p>",
    "<tts:style>x</tts:style>",
    "<tts:style name=\"sad\" strength=\"1.5\">x</tts:style>",
    "<tts:style reference=\"file:/a.wav\">x</tts:style>",
    "<tts:normalize mode=\"strict\">x</tts:normalize>",
    "<tts:normalize mode=\"verbatim\" date-order=\"dmy\">x</tts:normalize>",
    "<tts:normalize reference-date=\"2023-02-29\">x</tts:normalize>",
    "<tts:normalize profile=\"General\">x</tts:normalize>",
    "<tts:normalize locale=\"und\">x</tts:normalize>",
    "<tts:do/>",
    "<tts:do kind=\"vocalization\" alphabet=\"ipa\"/>",
    "<tts:do kind=\"laugh\">x</tts:do>",
    "<tts:pause min=\"500ms\" max=\"300ms\"/>",
    "<tts:pause min=\"300ms\"/>",
    "<tts:options schema=\"urn:x\" value='{\"a\":1,\"a\":2}'>x</tts:options>",
    "<tts:options schema=\"urn:x\" value='{\"a\":9007199254740992}'>x</tts:options>",
    "<tts:options schema=\"urn:x\" value='[1]'>x</tts:options>",
    "<tts:options schema=\"urn:x\" value='{\"a\":1e400}'>x</tts:options>",
    "<tts:turn speaker=\"a\"><voice name=\"b\"><tts:turn speaker=\"c\">x</tts:turn></voice></tts:turn>",
    "<p><lang xml:lang=\"pl\"><s>x</s></lang></p>",
    "<s><tts:turn speaker=\"a\">x</tts:turn></s>",
    "<lookup ref=\"missing\">x</lookup>",
    "<s xml:id=\"1st\">x</s>",
    "<tts:style xmlns:tts=\"urn:speech:tts:2\" name=\"x\">x</tts:style>",
];

const LEXICON: &str = r#"<lexicon xml:id="names" uri="request:lexicon/names" type="application/pls+xml"/>"#;

#[test]
fn valid_values_and_nesting_parse() {
    for body in VALID {
        parse(&[&document(&format!("{LEXICON}{body}"))]).unwrap_or_else(|error| panic!("{body}: {error:?}"));
    }
}

#[test]
fn invalid_values_and_nesting_are_rejected_where_they_occur() {
    for body in INVALID {
        let source = document(body);
        let error = parse(&[&source]).expect_err(body);
        assert_eq!(error.code, Code::InvalidArgument, "{body}: {error:?}");
        assert!(error.offset >= OPEN.len() && error.offset < source.len() - "</speak>".len(), "{body}: offset {}", error.offset);
    }
}

#[test]
fn lexicons_precede_renderable_content_at_the_root() {
    for body in [format!("x{LEXICON}"), format!("<p>{LEXICON}x</p>"), format!("<break time=\"1s\"/>{LEXICON}")] {
        assert_eq!(parse(&[&document(&body)]).unwrap_err().code, Code::InvalidArgument, "{body}");
    }
    parse(&[&document(&format!("\n  {LEXICON}<!-- c -->{LEXICON}"))]).unwrap_err();
    parse(&[&document(&format!("\n  {LEXICON}<!-- c -->{}", LEXICON.replace("names", "places")))]).unwrap();
}
