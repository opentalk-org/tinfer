//! The device's sampler and delay pattern against logits made up here; they need a CUDA GPU
//! but no model.

use super::state::{Slot, State};
use super::{BEGIN_CODE, CODEBOOK_SIZE, CODEBOOKS, END_CODE};
use crate::gpu::{Context, DType, Gpu, Tensor};

const SLOTS: usize = 8;

fn setup() -> (Gpu, State, Tensor) {
    let context = Context::primary(0).unwrap();
    let mut gpu = Gpu::new(context).unwrap();
    let state = State::new(context, SLOTS, 64, 0).unwrap();
    gpu.reserve_for(|gpu| {
        gpu.alloc(DType::F32, 1, SLOTS, CODEBOOKS * CODEBOOK_SIZE, 0);
        Ok(())
    })
    .unwrap();
    state.clear(&mut gpu).unwrap();
    let logits = gpu.alloc(DType::F32, 1, SLOTS, CODEBOOKS * CODEBOOK_SIZE, 0);
    (gpu, state, logits)
}

/// Logits that make `code(slot, codebook)` each codebook's likeliest code by far.
fn peaked(code: impl Fn(usize, usize) -> usize) -> Vec<f32> {
    let mut logits = vec![0.0; SLOTS * CODEBOOKS * CODEBOOK_SIZE];
    for slot in 0..SLOTS {
        for codebook in 0..CODEBOOKS {
            logits[(slot * CODEBOOKS + codebook) * CODEBOOK_SIZE + code(slot, codebook)] = 50.0;
        }
    }
    logits
}

fn slot(index: usize) -> Slot {
    Slot { live: 1, countdown: -1, cap: 64, tagged: index as i32, plain: -1, top_k: 50, temperature: 0.8, seed: 7, ..Slot::default() }
}

#[test]
fn codebooks_start_one_row_after_another_and_the_stream_ends_six_rows_after_the_end_code() {
    let (mut gpu, state, logits) = setup();
    state.write(&mut gpu, 0, slot(0)).unwrap();
    for row in 0..20 {
        // Codebook 0 says the stream ends at row 10; every other code names its codebook.
        let ending = row == 10;
        gpu.upload(&logits, &peaked(|_, codebook| if ending && codebook == 0 { END_CODE as usize } else { 100 + codebook })).unwrap();
        state.draw(&mut gpu, &logits, SLOTS).unwrap();
    }
    let slots = state.slots(&mut gpu).unwrap();
    assert_eq!((slots[0].live, slots[0].count, slots[0].fill), (0, 17, 17));
    let rows = state.recorded(&mut gpu, 0, 17).unwrap();
    for (row, codes) in rows.chunks_exact(CODEBOOKS).enumerate() {
        for (codebook, code) in codes.iter().enumerate() {
            let expected = match (codebook > row, row == 10 && codebook == 0) {
                (true, _) => BEGIN_CODE,
                (false, true) => END_CODE,
                (false, false) => 100 + codebook as i32,
            };
            assert_eq!(*code, expected, "row {row} codebook {codebook}");
        }
    }
    // The slots the host never took stay where they are.
    assert_eq!((slots[1].live, slots[1].count, slots[1].fill), (0, 0, 0));
}

#[test]
fn a_slot_stops_at_its_cap() {
    let (mut gpu, state, logits) = setup();
    state.write(&mut gpu, 3, Slot { cap: 5, ..slot(3) }).unwrap();
    gpu.upload(&logits, &peaked(|_, codebook| codebook)).unwrap();
    for _ in 0..9 {
        state.draw(&mut gpu, &logits, SLOTS).unwrap();
    }
    let slots = state.slots(&mut gpu).unwrap();
    assert_eq!((slots[3].live, slots[3].count), (0, 5));
}

#[test]
fn equal_logits_keep_the_lowest_codes_and_their_seeded_noise() {
    let (mut gpu, state, logits) = setup();
    let mut values = vec![f32::NEG_INFINITY; SLOTS * CODEBOOKS * CODEBOOK_SIZE];
    for (index, book) in values.chunks_exact_mut(CODEBOOK_SIZE).enumerate() {
        book[5] = -0.0;
        book[257] = 0.0;
        book[END_CODE as usize] = 100.0;
        if index < CODEBOOKS {
            book[3] = f32::NAN;
            book[258..=1024].fill(0.0);
        }
    }
    gpu.upload(&logits, &values).unwrap();
    // Slot 1 has the same two choices without a cutoff. Open text masks the end code.
    for (index, top_k) in [2, CODEBOOK_SIZE as i32].into_iter().enumerate() {
        state.write(&mut gpu, index, Slot { delay: CODEBOOKS as i32, open: 1, top_k, ..slot(index) }).unwrap();
    }
    for _ in 0..32 {
        state.draw(&mut gpu, &logits, SLOTS).unwrap();
    }
    let ranked = state.recorded(&mut gpu, 0, 32).unwrap();
    assert_eq!(ranked, state.recorded(&mut gpu, 1, 32).unwrap());
    assert!(ranked.contains(&5) && ranked.contains(&257));
}

#[test]
fn sampling_stays_within_the_top_codes_and_repeats_with_its_seed() {
    let (mut gpu, state, logits) = setup();
    // Codes rise in likelihood, gently, up to code 102; the end code is never among the top.
    let rising = (0..SLOTS * CODEBOOKS * CODEBOOK_SIZE)
        .map(|index| {
            let code = index % CODEBOOK_SIZE;
            if code <= 102 { code as f32 * 0.01 } else { 0.0 }
        })
        .collect::<Vec<_>>();
    gpu.upload(&logits, &rising).unwrap();
    for index in 0..4 {
        // Slots 0 and 1 share a seed, slot 2 has its own, slot 3 takes the likeliest.
        let seed = if index == 2 { 8 } else { 7 };
        let temperature = if index == 3 { 0.0 } else { 0.8 };
        state.write(&mut gpu, index, Slot { delay: CODEBOOKS as i32, top_k: 3, seed, temperature, ..slot(index) }).unwrap();
    }
    for _ in 0..40 {
        state.draw(&mut gpu, &logits, SLOTS).unwrap();
    }
    let rows = (0..4).map(|index| state.recorded(&mut gpu, index, 40).unwrap()).collect::<Vec<_>>();
    assert!(rows[0].iter().all(|code| (100..103).contains(code)), "codes outside the top three");
    assert!((100..103).all(|code| rows[0].contains(&code)), "a top code never drawn in 320 draws");
    assert_eq!(rows[0], rows[1]);
    assert_ne!(rows[0], rows[2]);
    assert!(rows[3].iter().all(|code| *code == 102));
}

/// Uploads slot 0's logits as the tagged ones and slot 1's as the plain ones of a pair
/// that takes the likeliest code, and returns the row both slots drew.
fn guided_row(tagged: &[(usize, f32)], plain: &[(usize, f32)], guidance: f32) -> Vec<i32> {
    let (mut gpu, state, logits) = setup();
    let mut values = vec![0.0f32; SLOTS * CODEBOOKS * CODEBOOK_SIZE];
    for codebook in 0..CODEBOOKS {
        for (code, value) in tagged {
            values[codebook * CODEBOOK_SIZE + code] = *value;
        }
        for (code, value) in plain {
            values[(CODEBOOKS + codebook) * CODEBOOK_SIZE + code] = *value;
        }
    }
    gpu.upload(&logits, &values).unwrap();
    for index in 0..2 {
        state.write(&mut gpu, index, Slot { delay: CODEBOOKS as i32, tagged: 0, plain: 1, guidance, temperature: 0.0, ..slot(index) }).unwrap();
    }
    state.draw(&mut gpu, &logits, SLOTS).unwrap();
    let row = state.recorded(&mut gpu, 0, 1).unwrap();
    assert_eq!(row, state.recorded(&mut gpu, 1, 1).unwrap(), "both slots of a pair record the row");
    row
}

#[test]
fn a_guided_pair_draws_one_row_from_how_the_tags_move_the_plain_logits() {
    // The plain logits favour code 20 and the tagged ones code 10; guidance 4 moves the plain
    // logits four times the way the tags do, which favours code 10 outright.
    let row = guided_row(&[(10, 5.0), (20, 4.0)], &[(10, -20.0), (20, 60.0)], 4.0);
    assert_eq!(row, [10; CODEBOOKS]);
}

#[test]
fn guidance_leaves_the_end_code_to_the_tagged_logits() {
    // The tagged logits put the end code well below code 10, the plain ones further below:
    // moved like an audio code, it would come out on top and end the stream.
    let end = END_CODE as usize;
    let row = guided_row(&[(10, 5.0), (end, -5.0)], &[(10, 5.0), (end, -15.0)], 4.0);
    assert_eq!(row, [10; CODEBOOKS]);
    // Where the tagged logits do end the stream, guidance does not keep it going.
    let row = guided_row(&[(10, 5.0), (end, 20.0)], &[(10, -40.0), (end, 20.0)], 4.0);
    assert_eq!(row, [END_CODE; CODEBOOKS]);
}
