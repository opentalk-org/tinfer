use espeak_align_core::Engine;

/// A long clause with several one-letter words used to lose its true path in the search:
/// a run of words came back with no phonemes and their sounds landed on the words after.
#[test]
fn every_word_of_a_long_clause_keeps_its_phonemes() {
    let engine = Engine::new("pl", true, 2).unwrap();
    let text = "Kontaktuję się z  Panem ponieważ zależy mi na ustaleniu terminu spłaty zadłużenia wynikającego z  umowy o świadczenie usług i zakup sprzętu na raty zawartego z Polkomtel Sp. z o.o.. Aktualna kwota zadłużenia to dziewięćdziesiąt siedem złotych i dwadzieścia cztery grosze";
    let spans = engine.align_with_spans(text, ";:,.!?¡¿—–…\"«»“”", 2);
    let silent = spans.iter().filter(|span| span.token.chars().any(char::is_alphanumeric) && span.phonemes.trim().is_empty()).map(|span| span.token.as_str()).collect::<Vec<_>>();
    assert_eq!(silent, Vec::<&str>::new());
    let polkomtel = spans.iter().find(|span| span.token.trim() == "Polkomtel").unwrap();
    assert_eq!(polkomtel.phonemes.trim(), "pɔlkˈɔmtɛl");
}
