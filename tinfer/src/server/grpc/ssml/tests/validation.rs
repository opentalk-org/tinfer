//! Every profile value grammar and containment rule, each with a valid and an invalid case.

use super::super::Code;
use super::{OPEN, document, parse};

const VALID: [&str; 23] = [
    "<prosody rate=\"80%\" pitch=\"-2st\" volume=\"-6dB\">x</prosody>",
    "<prosody rate=\"default\" pitch=\"+1.5st\" volume=\"silent\">x</prosody>",
    "<prosody duration=\"2s\">x <break time=\"1s\"/></prosody>",
    "<emphasis strength=\"0.5\">x</emphasis><emphasis strength=\"0\">y</emphasis>",
    "<break/><break time=\"0.5s\"/><break time=\"300ms-0.5s\"/><break time=\"1s-1s\"/>",
    "<say-as interpret-as=\"date\" format=\"ymd\">2026-01-05</say-as>",
    "<spell>API</spell>",
    "<sub alias=\"\">silent</sub><sub alias=\"x\"/>",
    "<phoneme alphabet=\"ipa\" ph=\"təˈmeɪtoʊ\">tomato</phoneme>",
    "<turn voice=\"tinfer/a\" stability=\"0.7\">x</turn><turn prompt=\"an old man\">y</turn><turn reference=\"asset:take-3\">z</turn>",
    "<lang xml:lang=\"und\">x</lang><lang xml:lang=\"zh-Hant-TW\">y</lang>",
    "<style name=\"sad\" strength=\"0.5\">x</style><style prompt=\"quietly\">y</style>",
    "<style reference=\"asset:take-3\">x</style>",
    "<normalize mode=\"verbatim\" xml:lang=\"en-GB\">AB-1</normalize>",
    "<normalize profile=\"general/1\" date-order=\"dmy\" time-zone=\"Europe/Warsaw\" reference-date=\"2024-02-29\">x</normalize>",
    "<do name=\"laugh\"/><do prompt=\"a short laugh\"/><do text=\"hmm\"/><do alphabet=\"ipa\" ph=\"mː\"/>",
    "<options schema=\"urn:speech:provider:vocu:1\" value='{\"a\":[1,2.5,{\"b\":null}],\"c\":-9007199254740991}'>x</options>",
    "<style name=\"calm\"><turn voice=\"a\">x</turn></style>",
    "<lookup ref=\"names\">x</lookup>",
    "<mark name=\"a\"/><mark name=\"b\"/>",
    "<prosody duration=\"1s\"><prosody pitch=\"+1st\">x</prosody></prosody>",
    "<turn voice=\"a\">x</turn><turn voice=\"a\">y</turn>",
    "<turn voice=\"a\"/>",
];

const INVALID: [&str; 66] = [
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
    "<prosody duration=\"2s\" tolerance=\"5ms\">x</prosody>",
    "<prosody duration=\"2s\"><prosody rate=\"90%\">x</prosody></prosody>",
    "<prosody duration=\"2s\"><style name=\"a\"><prosody duration=\"1s\">x</prosody></style></prosody>",
    "<emphasis>x</emphasis>",
    "<emphasis strength=\"1.5\">x</emphasis>",
    "<emphasis level=\"strong\">x</emphasis>",
    "<break strength=\"weak\"/>",
    "<break time=\"300\"/>",
    "<break time=\".5s\"/>",
    "<break time=\"1e3ms\"/>",
    "<break time=\"500ms-300ms\"/>",
    "<break time=\"300ms-\"/>",
    "<pause min=\"300ms\" max=\"500ms\"/>",
    "<say-as>x</say-as>",
    "<say-as interpret-as=\"characters\">x</say-as>",
    "<say-as interpret-as=\"date\"><mark name=\"m\"/>x</say-as>",
    "<spell><mark name=\"m\"/>x</spell>",
    "<sub>x</sub>",
    "<phoneme alphabet=\"ipa\">x</phoneme>",
    "<audio src=\"asset:door-chime-v1\"/>",
    "<native dialect=\"provider/dialect@1\">x</native>",
    "<lexicon xml:id=\"names\" uri=\"asset:names\"/>",
    "<voice name=\"a\">x</voice>",
    "<turn>x</turn>",
    "<turn speaker=\"a\">x</turn>",
    "<turn voice=\"a\" prompt=\"an old man\">x</turn>",
    "<turn voice=\"a\" stability=\"2\">x</turn>",
    "<turn voice=\"a\" gender=\"female\">x</turn>",
    "<lang xml:lang=\"e\">x</lang>",
    "<lang>x</lang>",
    "<p xml:lang=\"en\">x",
    "<style>x</style>",
    "<style name=\"sad\" prompt=\"quietly\">x</style>",
    "<style preset=\"m/p\">x</style>",
    "<style prompt=\"\">x</style>",
    "<style name=\"sad\" strength=\"1.5\">x</style>",
    "<style reference=\"file:/a.wav\">x</style>",
    "<normalize mode=\"strict\">x</normalize>",
    "<normalize mode=\"verbatim\" date-order=\"dmy\">x</normalize>",
    "<normalize reference-date=\"2023-02-29\">x</normalize>",
    "<normalize profile=\"General\">x</normalize>",
    "<normalize xml:lang=\"und\">x</normalize>",
    "<normalize locale=\"en-GB\">x</normalize>",
    "<do/>",
    "<do kind=\"laugh\"/>",
    "<do alphabet=\"ipa\"/>",
    "<do name=\"laugh\" text=\"ha\"/>",
    "<do name=\"laugh\">x</do>",
    "<options schema=\"urn:x\" value='{\"a\":1,\"a\":2}'>x</options>",
    "<options schema=\"urn:x\" value='{\"a\":9007199254740992}'>x</options>",
    "<options schema=\"urn:x\" value='[1]'>x</options>",
    "<options schema=\"urn:x\" value='{\"a\":1e400}'>x</options>",
    "<turn voice=\"a\"><turn voice=\"c\">x</turn></turn>",
    "<lang xml:lang=\"pl\"><turn voice=\"a\">x</turn></lang>",
    "<turn voice=\"a\" xml:id=\"1st\">x</turn>",
    "<style xmlns:tts=\"urn:speech:tts:1\" name=\"x\">x</style>",
];

#[test]
fn valid_values_and_nesting_parse() {
    for body in VALID {
        parse(&[&document(body)]).unwrap_or_else(|error| panic!("{body}: {error:?}"));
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
