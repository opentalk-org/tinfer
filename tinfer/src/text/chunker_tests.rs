use super::chunker::{Chunker, Input, PreparedChunk};

fn texts(chunks: &[PreparedChunk]) -> Vec<&str> {
    chunks.iter().map(|chunk| chunk.text.as_str()).collect()
}

const LONG: &str = "This sentence is written to be comfortably longer than the one hundred and twenty characters that let a chunk stand alone.";

#[test]
fn short_sentences_join_until_the_chunk_is_long_enough() {
    let chunker = Chunker::new("en").unwrap();
    let text = format!("Hello. Thanks. {LONG} Bye.");
    let chunks = chunker.prepare(&text, 0, Input::Ended);

    assert_eq!(texts(&chunks), [format!("Hello. Thanks. {LONG} ").as_str(), "Bye."]);
}

#[test]
fn a_long_sentence_stays_whole_up_to_the_limit() {
    let chunker = Chunker::new("en").unwrap();
    let sentence = format!("{}, and {} end.", "word ".repeat(40).trim_end(), "more ".repeat(30));
    assert!(sentence.chars().count() > 300 && sentence.chars().count() <= 400);

    assert_eq!(texts(&chunker.prepare(&sentence, 0, Input::Ended)), [sentence.as_str()]);
}

#[test]
fn an_overlong_sentence_is_cut_at_a_comma_then_at_a_space() {
    let chunker = Chunker::new("en").unwrap();
    let clause = "word ".repeat(60);
    let with_comma = format!("{}, {}end.", clause.trim_end(), clause);
    let chunks = chunker.prepare(&with_comma, 0, Input::Ended);
    assert_eq!(texts(&chunks), [format!("{}, ", clause.trim_end()).as_str(), format!("{clause}end.").as_str()]);

    let without = format!("{}end.", "word ".repeat(100));
    let chunks = chunker.prepare(&without, 0, Input::Ended);
    assert_eq!(texts(&chunks), ["word ".repeat(80).as_str(), format!("{}end.", "word ".repeat(20)).as_str()]);
}

#[test]
fn open_input_holds_the_last_sentence_and_a_short_chunk() {
    let chunker = Chunker::new("en").unwrap();
    assert_eq!(chunker.prepare("Hello. Still typing", 0, Input::Open), []);

    let text = format!("{LONG} Hello. Still typing");
    let chunks = chunker.prepare(&text, 0, Input::Open);
    assert_eq!(texts(&chunks), [format!("{LONG} ").as_str()]);
}

#[test]
fn spans_are_contiguous_bytes_from_the_offset() {
    let chunker = Chunker::new("pl").unwrap();
    let first = "Zażółć gęślą jaźń i pchnij w tę łódź jeża lub ośm skrzyń fig, a potem idź dalej bez żadnego zatrzymywania się po drodze do domu.";
    let text = format!("{first}  Koniec.  ");
    let chunks = chunker.prepare(&text, 5, Input::Ended);

    assert_eq!(chunks.iter().map(|chunk| chunk.text.as_str()).collect::<String>(), text);
    assert_eq!(chunks[0].source.start, 5);
    assert_eq!(chunks.last().unwrap().source.end, 5 + text.len());
    assert!(chunks.windows(2).all(|pair| pair[0].source.end == pair[1].source.start));
}

#[test]
fn a_pause_gives_up_whole_sentences_but_not_one_cut_off_mid_way() {
    let chunker = Chunker::new("en").unwrap();
    assert_eq!(texts(&chunker.prepare("Hello. Still typing", 0, Input::Paused)), ["Hello. "]);
    assert_eq!(texts(&chunker.prepare("Hello. All typed.", 0, Input::Paused)), ["Hello. All typed."]);
    assert_eq!(chunker.prepare("Still typing", 0, Input::Paused), []);
}
