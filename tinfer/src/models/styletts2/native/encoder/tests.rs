//! Compares each stage of the token half with fp32 PyTorch activations, each stage fed the
//! reference's inputs to it; see `testing`.

use super::super::{FEATURES, Network, TEXT};
use super::super::testing::{Reference, check, setup, upload};
use super::diffusion::Conditioning;
use super::{EncoderInput, EncoderOutput, EncoderRunner, StyleControls};
use crate::gpu::ops::{Activation, Lengths, cast};
use crate::gpu::{Context, DType, Gpu, RowPool, Rows};

const BATCH: usize = 2;

struct Inputs {
    tokens: Vec<i32>,
    lengths: Vec<i32>,
    rows: usize,
}

fn inputs(reference: &Reference) -> Inputs {
    let (tokens, shape) = reference.get("a.in.tokens");
    let (mask, _) = reference.get("a.in.mask");
    assert!(mask.iter().all(|masked| *masked == 0.0), "the reference items are unpadded");
    Inputs { tokens: tokens.iter().map(|token| *token as i32).collect(), lengths: vec![shape[1] as i32; BATCH], rows: shape[1] }
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS / TINFER_NATIVE_REFERENCE"]
fn encoder_stages_match_reference() {
    let (reference, network, mut gpu) = setup();
    let encoder = &network.encoder;
    gpu.reserve_for(|gpu| stages(gpu, encoder, &reference, false)).unwrap();
    stages(&mut gpu, encoder, &reference, true).unwrap();
}

fn stages(gpu: &mut Gpu, encoder: &super::Encoder, reference: &Reference, compare: bool) -> crate::Result<()> {
    let input = inputs(reference);
    let output = |name: &str| reference.get(&format!("a.out.{name}")).0;
    let rows = input.rows;
    let mark = gpu.mark();
    let tokens = gpu.alloc(DType::I32, BATCH, rows, 1, 0);
    gpu.upload(&tokens, &input.tokens)?;
    let lengths = gpu.alloc(DType::I32, BATCH, 1, 1, 0);
    gpu.upload(&lengths, &input.lengths)?;
    let lengths = Lengths(lengths.ptr);

    let text = gpu.alloc(DType::F32, BATCH, rows, 512, 0);
    encoder.text.run(gpu, tokens.ptr, lengths, &text)?;
    let bert = gpu.alloc(DType::F32, BATCH, rows, 768, 0);
    encoder.albert.run(gpu, tokens.ptr, lengths, &bert)?;

    let reference_bert = upload(gpu, BATCH, rows, 768, &output("bert"), DType::F32);
    let operand = gpu.alloc(DType::F16, BATCH, rows, 768, 0);
    cast(gpu, &reference_bert, &operand, Activation::NONE)?;
    let projected = gpu.alloc(DType::F32, BATCH, rows, 512, 0);
    encoder.bert_encoder.run(gpu, &operand, projected.ptr, 512)?;

    let (sigmas, _) = reference.get("a.in.sigmas");
    let steps = 4;
    let style_reference = upload(gpu, BATCH, 1, 256, &reference.get("a.in.ref_s").0, DType::F32);
    let scale = upload(gpu, BATCH, 1, 1, &reference.get("a.in.scale").0, DType::F32);
    let noise = upload(gpu, BATCH, 1, 256, &reference.get("a.in.noise").0, DType::F32);
    let (step_noise, _) = reference.get("a.in.step_noise");
    let step_noise = (0..steps)
        .map(|step| {
            let values = (0..BATCH).flat_map(|item| step_noise[(item * steps + step) * 256..][..256].to_vec()).collect::<Vec<_>>();
            upload(gpu, BATCH, 1, 256, &values, DType::F32)
        })
        .collect::<Vec<_>>();
    let sampled = (0..steps).map(|_| gpu.alloc(DType::F32, BATCH, 1, 256, 0)).collect::<Vec<_>>();
    let condition = Conditioning { bert: &reference_bert, reference: &style_reference, scale: &scale, lengths };
    encoder.diffusion.sample(gpu, &noise, &step_noise, &sigmas[..steps + 1], &condition, &sampled)?;

    let reference_projected = upload(gpu, BATCH, rows, 512, &reference.channels_last("a.out.duration_encoding"), DType::F32);
    let style = upload(gpu, BATCH, 1, 128, &output("style"), DType::F32);
    let encoded = gpu.alloc(DType::F32, BATCH, rows, 640, 0);
    let durations = gpu.alloc(DType::F32, BATCH, rows, 1, 0);
    encoder.duration.run(gpu, &reference_projected, &style, lengths, &encoded, &durations)?;
    if compare {
        check("text", &gpu.download::<f32>(&text)?, &reference.channels_last("a.out.text"), 5e-3);
        check("bert", &gpu.download::<f32>(&bert)?, &output("bert"), 5e-3);
        check("duration encoding", &gpu.download::<f32>(&projected)?, &reference.channels_last("a.out.duration_encoding"), 5e-3);
        for (index, step) in sampled.iter().enumerate() {
            check(&format!("diffusion step {index}"), &gpu.download::<f32>(step)?, &output(&format!("step{index}")), 1e-2);
        }
        check("encoded", &gpu.download::<f32>(&encoded)?, &output("encoded"), 5e-3);
        check("durations", &gpu.download::<f32>(&durations)?, &output("duration"), 5e-3);
    }
    gpu.release(mark);
    Ok(())
}

/// Host inputs for `EncoderRunner::run` from the reference's, owned so tests can reshape them.
struct Owned {
    tokens: Vec<i32>,
    lengths: Vec<i32>,
    targets: Vec<i32>,
    floats: [Vec<f32>; 9],
    flags: [Vec<i32>; 2],
}

impl Owned {
    fn new(reference: &Reference) -> Self {
        let input = inputs(reference);
        let get = |name: &str| reference.get(&format!("a.in.{name}")).0;
        let flags = |name: &str| get(name).iter().map(|flag| *flag as i32).collect::<Vec<_>>();
        let names = ["scale", "alpha", "beta", "style_interpolation", "previous_s", "ref_s", "noise", "step_noise", "sigmas"];
        Self {
            tokens: input.tokens,
            lengths: input.lengths,
            targets: vec![0; BATCH],
            floats: names.map(get),
            flags: [flags("use_diffusion"), flags("has_previous")],
        }
    }

    fn input(&self) -> EncoderInput<'_> {
        let [scale, alpha, beta, interpolation, previous, reference, noise, step_noise, sigmas] = &self.floats;
        EncoderInput {
            batch: self.lengths.len(),
            tokens: &self.tokens,
            lengths: &self.lengths,
            targets: &self.targets,
            reference,
            noise,
            step_noise,
            sigmas: &sigmas[..5],
            controls: StyleControls {
                scale,
                alpha,
                beta,
                use_diffusion: &self.flags[0],
                has_previous: &self.flags[1],
                previous,
                interpolation,
            },
        }
    }

    /// Item `item` alone, its tokens cut to `length`.
    fn single(&self, item: usize, length: usize) -> Self {
        let rows = self.tokens.len() / self.lengths.len();
        let slice = |values: &Vec<f32>| {
            let width = values.len() / self.lengths.len();
            values[item * width..(item + 1) * width].to_vec()
        };
        let sigmas = self.floats.len() - 1;
        let floats = std::array::from_fn(|index| if index == sigmas { self.floats[index].clone() } else { slice(&self.floats[index]) });
        Self {
            tokens: self.tokens[item * rows..item * rows + length].to_vec(),
            lengths: vec![length as i32],
            targets: vec![0],
            floats,
            flags: self.flags.clone().map(|flags| vec![flags[item]]),
        }
    }

    /// Places each item's features in rows of `store` of its own.
    fn place(&mut self, store: &RowPool) -> Vec<Rows> {
        assert!(store.capacity(512, self.lengths.len()) >= self.lengths.len(), "the pool holds every item");
        let rows = self.lengths.iter().map(|length| store.allocate(*length as usize)).collect::<Vec<_>>();
        self.targets = rows.iter().map(|rows| rows.start as i32).collect();
        rows
    }
}

/// An encoder run's host output with every item's text and duration features read back from
/// the store, concatenated.
struct Encoded {
    output: EncoderOutput,
    text: Vec<f32>,
    encoded: Vec<f32>,
}

fn encode(runner: &mut EncoderRunner, network: &Network, store: &RowPool, owned: &Owned, rows: &[Rows]) -> Encoded {
    let output = runner.run(&network.encoder, &owned.input()).unwrap();
    let (mut text, mut encoded) = (Vec::new(), Vec::new());
    for rows in rows {
        for row in store.download(rows).unwrap().chunks(FEATURES) {
            text.extend(&row[..TEXT]);
            encoded.extend(&row[TEXT..]);
        }
    }
    Encoded { output, text, encoded }
}

fn runner(network: &Network, context: Context, store: &RowPool, largest: &Owned) -> EncoderRunner {
    EncoderRunner::new(&network.encoder, context, store.table(), &largest.input()).unwrap()
}

/// The whole token half through `EncoderRunner`, whose style blend is checked here, and the
/// same call replayed from its graph.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS / TINFER_NATIVE_REFERENCE"]
fn encoder_matches_reference() {
    let (reference, network, gpu) = setup();
    let store = RowPool::new(gpu.context, FEATURES, 1024).unwrap();
    let mut owned = Owned::new(&reference);
    let rows = owned.place(&store);
    let mut runner = runner(&network, gpu.context, &store, &owned);
    let captured = encode(&mut runner, &network, &store, &owned, &rows);
    let expected = |name: &str| reference.get(&format!("a.out.{name}")).0;
    check("run text", &captured.text, &reference.channels_last("a.out.text"), 5e-3);
    check("run style", &captured.output.style, &expected("style"), 2e-2);
    check("run reference", &captured.output.reference, &expected("ref"), 2e-2);
    check("run encoded", &captured.encoded, &expected("encoded"), 2e-2);
    check("run durations", &captured.output.durations.concat(), &expected("duration"), 2e-2);
    let replayed = encode(&mut runner, &network, &store, &owned, &rows);
    assert!(
        replayed.text == captured.text
            && replayed.encoded == captured.encoded
            && replayed.output.durations == captured.output.durations
            && replayed.output.style == captured.output.style,
        "the replayed graph differs from the call that captured it"
    );
}

/// A padded item gives what it gives alone: padding rows never reach the real ones, so an
/// item's style and durations do not depend on its batch-mates.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS / TINFER_NATIVE_REFERENCE"]
fn padded_item_matches_itself_alone() {
    let (reference, network, gpu) = setup();
    let store = RowPool::new(gpu.context, FEATURES, 1024).unwrap();
    let length = 30;
    let mut batched = Owned::new(&reference);
    let rows = batched.tokens.len() / BATCH;
    batched.lengths[1] = length as i32;
    batched.tokens[rows + length..].fill(0);
    let mut alone = batched.single(1, length);
    let (batched_rows, alone_rows) = (batched.place(&store), alone.place(&store));
    let mut runner = runner(&network, gpu.context, &store, &batched);
    let together = encode(&mut runner, &network, &store, &batched, &batched_rows);
    let single = encode(&mut runner, &network, &store, &alone, &alone_rows);
    // Not bitwise: the matrix library picks its kernels by shape. A leak from padding would
    // show at the scale of the features themselves.
    check("padded text", &together.text[batched.lengths[0] as usize * 512..], &single.text, 1e-3);
    check("padded style", &together.output.style[128..], &single.output.style, 1e-3);
    check("padded reference", &together.output.reference[128..], &single.output.reference, 1e-3);
    check("padded encoded", &together.encoded[batched.lengths[0] as usize * 640..], &single.encoded, 1e-3);
    check("padded durations", &together.output.durations[1], &single.output.durations[0], 1e-3);
}
