//! The adapter kernels against the same sums made on the host; they need a CUDA GPU but no
//! model.

use half::f16;

use super::adapt::{Adapted, Adapting, Entry, adapted, group, positions};
use crate::gpu::{Context, DType, Gpu, Tensor};

const ROWS: usize = 40;
const INPUTS: usize = 1024;
const OUTPUTS: usize = 192;
/// A rank of one piece, one short of a chunk, and one of more than a chunk.
const RANKS: [usize; 3] = [16, 48, 112];
const LARGEST: usize = 128;

struct Random(u64);

impl Random {
    /// A whole number from `-range` to `range`.
    fn next(&mut self, range: i64) -> i64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as i64).rem_euclid(2 * range + 1) - range
    }
}

struct Matrix {
    a: Vec<i8>,
    a_scale: Vec<f32>,
    b: Vec<i8>,
    b_scale: Vec<f32>,
}

fn held<T: Copy>(gpu: &mut Gpu, dtype: DType, cols: usize, values: &[T]) -> Tensor {
    let tensor = gpu.alloc(dtype, 1, size_of_val(values) / dtype.size() / cols, cols, 0);
    gpu.upload(&tensor, values).unwrap();
    tensor
}

/// What the kernels should add to a row of adapter `matrix`.
fn expected(matrix: &Matrix, rank: usize, input: &[f32]) -> Vec<f64> {
    let low = (0..rank).map(|j| (0..INPUTS).map(|k| f64::from(input[k]) * f64::from(matrix.a[k * rank + j])).sum::<f64>() * f64::from(matrix.a_scale[j]));
    let low = low.collect::<Vec<_>>();
    (0..OUTPUTS).map(|m| (0..rank).map(|j| low[j] * f64::from(matrix.b[j * OUTPUTS + m])).sum::<f64>() * f64::from(matrix.b_scale[m])).collect()
}

#[test]
fn rows_get_what_their_own_adapter_adds_and_rows_without_one_stay_as_they_are() {
    let context = Context::primary(0).unwrap();
    let mut gpu = Gpu::new(context).unwrap();
    gpu.reserve_for(|gpu| {
        gpu.alloc(DType::I8, 1, 1, 32 << 20, 0);
        Ok(())
    })
    .unwrap();
    let mut random = Random(11);
    let matrices = RANKS.map(|rank| Matrix {
        a: (0..INPUTS * rank).map(|_| random.next(127) as i8).collect(),
        a_scale: (0..rank).map(|_| (random.next(40) + 60) as f32 * 1e-4).collect(),
        b: (0..rank * OUTPUTS).map(|_| random.next(127) as i8).collect(),
        b_scale: (0..OUTPUTS).map(|_| (random.next(40) + 60) as f32 * 1e-4).collect(),
    });
    // Sixteenths up to four are exact in both bf16 and fp16, so the host and the device read the same input.
    let input = (0..ROWS * INPUTS).map(|_| random.next(64) as f32 / 16.0).collect::<Vec<_>>();
    let before = (0..ROWS * OUTPUTS).map(|_| random.next(1000) as f32 / 8.0).collect::<Vec<_>>();
    // Adapters out of order, one over more than a tile of rows, and rows without any.
    let adapters = (0..ROWS).map(|row| [1, -1, 0, 1, 2, 1, 1][row % 7]).collect::<Vec<i32>>();

    let entries = matrices
        .iter()
        .zip(RANKS)
        .map(|(matrix, rank)| Entry {
            a: held(&mut gpu, DType::I8, rank, &matrix.a).ptr,
            a_scale: held(&mut gpu, DType::F32, rank, &matrix.a_scale).ptr,
            b: held(&mut gpu, DType::I8, OUTPUTS, &matrix.b).ptr,
            b_scale: held(&mut gpu, DType::F32, OUTPUTS, &matrix.b_scale).ptr,
        })
        .collect::<Vec<_>>();
    let (order, slots) = group(&adapters);
    let adapting = Adapting {
        order: held(&mut gpu, DType::I32, 1, &order).ptr,
        slots: held(&mut gpu, DType::I32, 1, &slots).ptr,
        rows: held(&mut gpu, DType::I32, 1, &adapters).ptr,
        table: held(&mut gpu, DType::U64, 4, &entries).ptr,
        ranks: held(&mut gpu, DType::I32, 1, &RANKS.map(|rank| rank as i32)).ptr,
        rank: LARGEST as i32,
        matrices: 1,
    };
    let x = held(&mut gpu, DType::F16, INPUTS, &input.iter().map(|value| f16::from_f32(*value)).collect::<Vec<_>>());
    let scratch = Adapted::new(&mut gpu, adapting, positions(ROWS), ROWS, INPUTS, OUTPUTS);

    let mut runs = Vec::new();
    for _ in 0..2 {
        gpu.upload(&scratch.delta, &before).unwrap();
        adapted(&mut gpu, Some(&scratch), 0, &x, OUTPUTS, |_| Ok(())).unwrap();
        runs.push(gpu.download::<f32>(&scratch.delta).unwrap());
    }
    assert!(runs[0].iter().zip(&runs[1]).all(|(first, second)| first.to_bits() == second.to_bits()), "two runs differ");

    for (row, adapter) in adapters.iter().enumerate() {
        let (after, before) = (&runs[0][row * OUTPUTS..][..OUTPUTS], &before[row * OUTPUTS..][..OUTPUTS]);
        if *adapter < 0 {
            assert_eq!(after, before, "row {row} has no adapter");
            continue;
        }
        let adapter = *adapter as usize;
        let wanted = expected(&matrices[adapter], RANKS[adapter], &input[row * INPUTS..][..INPUTS]);
        let error = after.iter().map(|added| f64::from(*added)).zip(&wanted).map(|(added, wanted)| (added - wanted).powi(2)).sum::<f64>().sqrt();
        let size = wanted.iter().map(|wanted| wanted * wanted).sum::<f64>().sqrt();
        // The low-rank product is kept as fp16.
        assert!(error < 3e-3 * size, "row {row} of adapter {adapter} is off by {:.2e} of {size:.2e}", error);
    }
}

#[test]
fn every_adapter_gets_whole_tiles_before_the_rows_left_over_share_one() {
    // Rows 0..20 with adapter 3, two rows without, rows 22..42 with adapter 1.
    let adapters = (0..42).map(|row| if row < 20 { 3 } else if row < 22 { -1 } else { 1 }).collect::<Vec<i32>>();
    let (order, slots) = group(&adapters);
    assert_eq!((order.len(), slots.len()), (positions(42), positions(42)));
    assert_eq!(order[..16], (22..38).collect::<Vec<i32>>());
    assert_eq!(order[16..32], (0..16).collect::<Vec<i32>>());
    // What is left of each has a tile to itself.
    assert_eq!((&order[32..36], &slots[32..36]), ([38, 39, 40, 41].as_slice(), [1; 4].as_slice()));
    assert_eq!((&order[48..52], &slots[48..52]), ([16, 17, 18, 19].as_slice(), [3; 4].as_slice()));
    assert_eq!(slots.iter().filter(|slot| **slot >= 0).count(), 40);
    assert_eq!(slots[..32], [[1; 16], [3; 16]].concat());
}

#[test]
fn adapters_share_tiles_once_there_are_more_than_tiles() {
    // Thirty-two rows, each with an adapter of its own, are all there is room for apart.
    let (order, slots) = group(&(0..32).collect::<Vec<i32>>());
    assert_eq!(order.iter().step_by(16).copied().take(32).collect::<Vec<_>>(), (0..32).collect::<Vec<i32>>());
    assert_eq!(slots.iter().filter(|slot| **slot >= 0).count(), 32);
    // Sixty-four do not fit apart, so they stand next to each other.
    let (order, slots) = group(&(0..64).collect::<Vec<i32>>());
    assert_eq!((&order[..64], &slots[..64]), ((0..64).collect::<Vec<i32>>().as_slice(), (0..64).collect::<Vec<i32>>().as_slice()));
    assert!(slots[64..].iter().all(|slot| *slot < 0));
}
