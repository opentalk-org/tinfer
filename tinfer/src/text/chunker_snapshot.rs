//! Pins the chunker's output over varied text, schedules and languages: chunk boundaries are
//! client-visible, so any change to them must show up here as a deliberate snapshot update.

use super::chunker::Chunker;

const TEXTS: [&str; 10] = [
    "Hello there. This is a test of the streaming chunker, which splits text; carefully! Does it work? Yes.",
    "Dr. Smith went to Washington D.C. on Jan. 5th, 2024 at 10:30 a.m. and paid $1,234.56 for it.",
    "First paragraph line one.\nLine two continues here without a period\n\nSecond paragraph starts here. And ends.",
    "Supercalifragilisticexpialidocious_is_a_very_long_token_without_spaces_that_must_be_cut_somewhere.",
    "Numbers 12345678901234567890 and https://example.com/a/very/long/path?query=value&other=thing expand.",
    "Zażółć gęślą jaźń. Pchnąć w tę łódź jeża lub ośm skrzyń fig, a potem iść dalej; koniec!",
    "No punctuation at all just words flowing on and on and on without any stops whatsoever here",
    "Short. Short. Short. Short. Short. Short. Short. Short.",
    "Wait... what?! Really?? Yes — truly — it is: \"quoted text\" (with parens) and more.",
    "   leading and trailing spaces   ",
];

const SCHEDULES: [&[usize]; 4] = [&[50], &[20, 40], &[120, 160, 250, 290], &[5, 10, 15]];

/// Every chunk as `index|start..end|text`, one per line, for each language, schedule and text.
fn render() -> String {
    let mut lines = Vec::new();
    for language in ["en", "pl"] {
        let chunker = Chunker::new(language).unwrap();
        for (schedule_index, schedule) in SCHEDULES.iter().enumerate() {
            for (text_index, text) in TEXTS.iter().enumerate() {
                for index in [0, 2] {
                    lines.push(format!("## {language} schedule {schedule_index} text {text_index} index {index}"));
                    for chunk in chunker.prepare(text, 7, index, schedule).unwrap() {
                        lines.push(format!("{}..{}|{:?}", chunk.source.start, chunk.source.end, chunk.text));
                    }
                }
            }
        }
    }
    lines.join("\n") + "\n"
}

#[test]
fn chunker_output_matches_the_snapshot() {
    let expected = include_str!("chunker_snapshot.txt");
    let actual = render();
    if actual != expected {
        let first = actual.lines().zip(expected.lines()).position(|(actual, expected)| actual != expected);
        panic!("chunker output changed; first differing line: {first:?}");
    }
}

