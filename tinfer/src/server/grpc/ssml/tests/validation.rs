//! Every profile value grammar and containment rule, each with a valid and an invalid case.

use super::super::Code;
use super::{OPEN, document, parse};

const VALID: [&str; 28] = [
    "<prosody rate=\"80%\" pitch=\"-2st\" volume=\"-6dB\">x</prosody>",
    "<prosody rate=\"default\" pitch=\"+1.5st\" volume=\"silent\">x</prosody>",
    "<prosody duration=\"2s\" tolerance=\"0ms\">x <break time=\"1s\"/></prosody>",
    "<emphasis>x</emphasis><emphasis level=\"reduced\">y</emphasis>",
    "<break strength=\"x-weak\"/><break/><break time=\"0.5s\" strength=\"none\"/>",
    "<say-as interpret-as=\"date\" format=\"ymd\">2026-01-05</say-as>",
    "<sub alias=\"\">silent</sub><sub alias=\"x\"/>",
    "<phoneme alphabet=\"ipa\" ph=\"təˈmeɪtoʊ\">tomato</phoneme>",
    "<audio src=\"asset:door-chime-v1\"/>",
    "<voice name=\"a\" stability=\"0.7\">x</voice><voice name=\"tinfer/b\" stability=\"1\">y</voice>",
    "<lang xml:lang=\"und\">x</lang><lang xml:lang=\"zh-Hant-TW\">y</lang>",
    "<style name=\"sad\" strength=\"0.5\">x</style><style prompt=\"\">y</style>",
    "<style reference=\"asset:take-3\" preset=\"m/p\">x</style>",
    "<normalize mode=\"verbatim\" locale=\"en-GB\">AB-1</normalize>",
    "<normalize profile=\"general/1\" date-order=\"dmy\" time-zone=\"Europe/Warsaw\" reference-date=\"2024-02-29\">x</normalize>",
    "<do kind=\"laugh\"/><do kind=\"vocalization\" text=\"hmm\" alphabet=\"ipa\" ph=\"mː\"/>",
    "<pause min=\"300ms\" max=\"0.5s\"/><pause min=\"1s\" max=\"1s\"/>",
    "<options schema=\"urn:speech:provider:vocu:1\" value='{\"a\":[1,2.5,{\"b\":null}],\"c\":-9007199254740991}'>x</options>",
    "<native dialect=\"provider/dialect@1\">&lt;tag&gt;</native>",
    "<turn speaker=\"alice\"><p><s>x</s></p><voice name=\"b\">y</voice></turn>",
    "<voice name=\"a\"><p>x</p><turn speaker=\"b\">y</turn></voice>",
    "<p><style name=\"calm\"><s>x</s></style></p>",
    "<s xml:id=\"first\">x</s><p xml:id=\"_p.2-b\">y</p>",
    "<lookup ref=\"names\">x</lookup>",
    "<mark name=\"a\"/><mark name=\"b\"/>",
    "<prosody duration=\"1s\"><prosody pitch=\"+1st\">x</prosody></prosody>",
    "<turn speaker=\"a\">x</turn><turn speaker=\"a\">y</turn>",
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
    "<prosody pitch=\"+1st\" tolerance=\"5ms\">x</prosody>",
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
    "<voice name=\"a\" stability=\"2\">x</voice>",
    "<voice name=\"a\" gender=\"female\">x</voice>",
    "<lang xml:lang=\"e\">x</lang>",
    "<lang>x</lang>",
    "<p xml:lang=\"en\">x</p>",
    "<style>x</style>",
    "<style name=\"sad\" strength=\"1.5\">x</style>",
    "<style reference=\"file:/a.wav\">x</style>",
    "<normalize mode=\"strict\">x</normalize>",
    "<normalize mode=\"verbatim\" date-order=\"dmy\">x</normalize>",
    "<normalize reference-date=\"2023-02-29\">x</normalize>",
    "<normalize profile=\"General\">x</normalize>",
    "<normalize locale=\"und\">x</normalize>",
    "<do/>",
    "<do kind=\"vocalization\" alphabet=\"ipa\"/>",
    "<do kind=\"laugh\">x</do>",
    "<pause min=\"500ms\" max=\"300ms\"/>",
    "<pause min=\"300ms\"/>",
    "<options schema=\"urn:x\" value='{\"a\":1,\"a\":2}'>x</options>",
    "<options schema=\"urn:x\" value='{\"a\":9007199254740992}'>x</options>",
    "<options schema=\"urn:x\" value='[1]'>x</options>",
    "<options schema=\"urn:x\" value='{\"a\":1e400}'>x</options>",
    "<turn speaker=\"a\"><voice name=\"b\"><turn speaker=\"c\">x</turn></voice></turn>",
    "<p><lang xml:lang=\"pl\"><s>x</s></lang></p>",
    "<s><turn speaker=\"a\">x</turn></s>",
    "<lookup ref=\"missing\">x</lookup>",
    "<s xml:id=\"1st\">x</s>",
    "<style xmlns:tts=\"urn:speech:tts:1\" name=\"x\">x</style>",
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
