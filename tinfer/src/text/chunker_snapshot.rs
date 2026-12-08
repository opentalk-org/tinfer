//! Pins the chunker's output over varied text and languages, for ended and open input: chunk boundaries are
//! client-visible, so any change to them must show up here as a deliberate snapshot update.

use super::chunker::{Chunker, Input};

const TEXTS: [&str; 12] = [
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
    "Kontaktuję się z Panem ponieważ chciałabym potwierdzić zbliżający się termin wpłaty raty w wysokości sto pięćdziesiąt dziewięć złotych i pięćdziesiąt pięć groszy, której termin płatności zgodnie z harmonogramem przypada na dzień trzydziestego pierwszego grudnia dwa tysiące dwudziestego piątego roku. Proszę o informację, kiedy dokona Pan wpłaty?",
    "Dziękuję. Jestem wirtualnym doradcą firmy. Informuję, iż współadministratorem Pana danych osobowych jest firma z siedzibą w Gdyni, a więcej informacji o zasadach przetwarzania danych można uzyskać na stronie internetowej, w zakładce poświęconej ochronie danych osobowych, albo telefonicznie pod numerem infolinii czynnej od poniedziałku do piątku w godzinach od ósmej do osiemnastej, z wyłączeniem dni ustawowo wolnych od pracy oraz przerw technicznych ogłaszanych z wyprzedzeniem.",
];

/// Every chunk as `start..end|text`, one per line, for each language, text and input state.
fn render() -> String {
    let mut lines = Vec::new();
    for language in ["en", "pl"] {
        let chunker = Chunker::new(language).unwrap();
        for (text_index, text) in TEXTS.iter().enumerate() {
            for input in [Input::Ended, Input::Paused, Input::Open] {
                lines.push(format!("## {language} text {text_index} {input:?}"));
                for chunk in chunker.prepare(text, 7, input) {
                    lines.push(format!("{}..{}|{:?}", chunk.source.start, chunk.source.end, chunk.text));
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

