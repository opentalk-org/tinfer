use std::time::Instant;
use espeak_align_core::Engine;

#[test]
#[ignore]
fn probe_timing() {
    let started = Instant::now();
    let engine = Engine::new("en-us", true, 16).unwrap();
    eprintln!("pool start {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
    let text = "The native runtime streams this text as it arrives.".to_string();
    for _ in 0..3 {
        let t = Instant::now();
        engine.text_to_phonemes(&text).unwrap();
        eprintln!("one chunk phonemize {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    for word in ["The", "native runtime", "streams this text"] {
        let t = Instant::now();
        engine.text_to_phonemes(word).unwrap();
        eprintln!("ngram {word:?} {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    for _ in 0..3 {
        let t = Instant::now();
        engine.align_batch_with_spans(&[text.clone()], ";:,.!?", 16);
        eprintln!("align 1 {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let texts = vec![text.clone(); 16];
    for _ in 0..3 {
        let t = Instant::now();
        engine.align_batch_with_spans(&texts, ";:,.!?", 16);
        eprintln!("align 16 {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}
