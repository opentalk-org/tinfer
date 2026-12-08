use super::super::{DType, Gpu, Operand, Product, Tensor, Weights};
use super::View;
use crate::Result;

const HIDDEN: usize = 256;
/// The most items one launch takes: every item's hidden state stays in each block's shared memory.
pub const MAX_ITEMS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct LstmParams {
    gates: View,
    output: View,
    weight_hh: [u64; 2],
    bias_hh: [u64; 2],
    lengths: u64,
    exchange: u64,
    counters: u64,
}

/// A one-layer bidirectional LSTM with hidden size 256: both directions' input projections in
/// one product per direction, then the recurrence kernel over every item at once, each
/// direction split across 32 blocks, or 64 for more than a few items.
pub struct Lstm {
    weight_ih: [Tensor; 2],
    bias_ih: [Tensor; 2],
    weight_hh: [Tensor; 2],
    bias_hh: [Tensor; 2],
}

impl Lstm {
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        let name = |kind: &str, direction: usize| format!("{prefix}.{kind}_l0{}", if direction == 0 { "" } else { "_reverse" });
        let load = |kind: &str, matrix: bool| -> Result<[Tensor; 2]> {
            let tensor = |direction| if matrix { weights.matrix(&name(kind, direction)) } else { weights.vector(&name(kind, direction)) };
            Ok([tensor(0)?, tensor(1)?])
        };
        let lstm = Self {
            weight_ih: load("weight_ih", true)?,
            bias_ih: load("bias_ih", false)?,
            weight_hh: load("weight_hh", true)?,
            bias_hh: load("bias_hh", false)?,
        };
        assert_eq!((lstm.weight_hh[0].rows, lstm.weight_hh[0].cols), (HIDDEN, 4 * HIDDEN), "LSTM hidden size must be {HIDDEN}");
        Ok(lstm)
    }

    pub fn inputs(&self) -> usize {
        self.weight_ih[0].cols
    }

    /// `input` fp16 `[B, T, In]` without halo; `output` fp32 `[B, T, 2 * 256]`. `lengths`, an
    /// int32 `[B]` on the device, stops each item's recurrence at its length; without it, all run T.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, output: &Tensor, lengths: Option<u64>) -> Result<()> {
        assert_eq!((input.dtype, input.halo, input.cols), (DType::F16, 0, self.inputs()), "LSTM input");
        assert_eq!((output.dtype, output.halo, output.cols, output.rows), (DType::F32, 0, 2 * HIDDEN, input.rows), "LSTM output");
        assert!(input.batch <= MAX_ITEMS, "LSTM over at most {MAX_ITEMS} items");
        let mark = gpu.mark();
        let gates = gpu.alloc(DType::F32, input.batch, input.rows, 8 * HIDDEN, 0);
        let exchange = gpu.alloc(DType::F32, 4, input.batch, HIDDEN, 0);
        let counters = gpu.alloc(DType::I32, 1, 1, 2, 0);
        gpu.zero(&counters)?;
        let rows = input.flat();
        for direction in 0..2 {
            gpu.product(&Product {
                m: 4 * HIDDEN,
                n: rows.rows,
                k: self.inputs(),
                batch: 1,
                a: Operand { ptr: self.weight_ih[direction].ptr, dtype: DType::F16, ld: self.inputs(), stride: 0, transposed: true },
                b: Operand { ptr: rows.ptr, dtype: DType::F16, ld: self.inputs(), stride: 0, transposed: false },
                d: Operand {
                    ptr: gates.ptr + (direction * 4 * HIDDEN * 4) as u64,
                    dtype: DType::F32,
                    ld: 8 * HIDDEN,
                    stride: 0,
                    transposed: false,
                },
                accumulate: false,
                bias: Some(self.bias_ih[direction].ptr),
            })?;
        }
        let params = LstmParams {
            gates: View::from(&gates),
            output: View::from(output),
            weight_hh: [self.weight_hh[0].ptr, self.weight_hh[1].ptr],
            bias_hh: [self.bias_hh[0].ptr, self.bias_hh[1].ptr],
            lengths: lengths.unwrap_or(0),
            exchange: exchange.ptr,
            counters: counters.ptr,
        };
        let (kernel, slices) = if input.batch > 2 { ("lstm_recurrent_64", 64) } else { ("lstm_recurrent_32", 32) };
        gpu.launch_resident(kernel, [slices, 2, 1], 256, params)?;
        gpu.release(mark);
        Ok(())
    }
}
