//! Every slot's state on the device, and the decode step that runs on it alone: sample each
//! slot's next row from the hidden state the step before left, fit it to the delay pattern,
//! record it, feed it through the layers and keep the new hidden state. Steps queue back to
//! back; the host only reads the slots' counters later.

use crate::Result;
use crate::gpu::ops::blocks;
use crate::gpu::{Buffer, Context, DType, Gpu, Pinned, Tensor};

use super::adapt::Adapting;
use super::body::{ROW_STEP, Rows, layers, logits};
use super::ops::RowIndex;
use super::{CODEBOOKS, HIDDEN, Network, PAGE, PointerHead, Pool, TABLE_PAGES};

/// One slot as the kernels of `codeclm_serve.cu` lay it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Slot {
    /// Generating: its rows are recorded and its position advances.
    pub live: i32,
    pub delay: i32,
    /// Rows left after the end code; negative before it.
    pub countdown: i32,
    /// Rows recorded.
    pub count: i32,
    /// The position its next row takes in its own table.
    pub fill: i32,
    /// Rows it may record.
    pub cap: i32,
    pub voice_table: i32,
    pub prefix_length: i32,
    /// The slot whose logits it samples from: itself, unless it follows a tagged twin.
    pub tagged: i32,
    /// The slot with the same text without tags, or negative.
    pub plain: i32,
    pub top_k: i32,
    pub guidance: f32,
    pub temperature: f32,
    pub seed: u32,
    /// It cannot end: more of its text is to come, or its last word is not said yet.
    /// After a finished sentence the model would end at a few words of the next instead of
    /// starting on them, and it ends some takes with their text unsaid.
    pub open: i32,
}

/// A prompt row the host adds to a step, after the slots' rows.
#[derive(Clone, Copy)]
pub struct FillRow {
    /// A text token, or negative for a row of `codes`.
    pub token: i32,
    pub codes: [i32; CODEBOOKS],
    pub prefix_table: i32,
    pub prefix_length: i32,
    pub own_table: i32,
    pub position: i32,
    /// The slot that samples its first row from this row's output, for a text's last token.
    pub target: Option<usize>,
}

pub struct State {
    slots: Buffer,
    sampled: Buffer,
    record: Buffer,
    hidden: Buffer,
    /// The pass's int32 row arrays, slot rows first: tokens, codes (8 a row), prefix table,
    /// prefix length, own table, position, rotary position, target.
    columns: [Buffer; 8],
    pub capacity: usize,
    pub max_rows: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SampleParams {
    slots: u64,
    logits: u64,
    sampled: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdvanceParams {
    slots: u64,
    sampled: u64,
    record: u64,
    rows: [u64; 7],
    count: i32,
    max_rows: i32,
    max_position: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeepParams {
    input: u64,
    output: u64,
    target: u64,
    rows: i32,
    width: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FramesParams {
    record: u64,
    windows: u64,
    output: u64,
    count: i32,
    frames: i32,
    max_rows: i32,
}

const TOKENS: usize = 0;
const CODES: usize = 1;
const TARGET: usize = 7;

impl State {
    /// State for `capacity` slots of at most `max_rows` rows, in passes that add up to
    /// `fill_rows` text rows.
    pub fn new(context: Context, capacity: usize, max_rows: usize, fill_rows: usize) -> Result<Self> {
        let rows = capacity + fill_rows;
        let column = |width: usize| Buffer::new(context, rows * width * size_of::<i32>());
        Ok(Self {
            slots: Buffer::new(context, capacity * size_of::<Slot>())?,
            sampled: Buffer::new(context, capacity * CODEBOOKS * size_of::<i32>())?,
            record: Buffer::new(context, capacity * max_rows * CODEBOOKS * size_of::<i32>())?,
            hidden: Buffer::new(context, capacity * HIDDEN * size_of::<f32>())?,
            columns: [column(1)?, column(CODEBOOKS)?, column(1)?, column(1)?, column(1)?, column(1)?, column(1)?, column(1)?],
            capacity,
            max_rows,
        })
    }

    fn ints(buffer: &Buffer, first: usize, rows: usize, cols: usize) -> Tensor {
        let ptr = buffer.ptr + (first * cols * size_of::<i32>()) as u64;
        Tensor { ptr, dtype: DType::I32, batch: 1, rows, cols, halo: 0 }
    }

    fn hidden(&self, rows: usize) -> Tensor {
        Tensor { ptr: self.hidden.ptr, dtype: DType::F32, batch: 1, rows, cols: HIDDEN, halo: 0 }
    }

    /// Zeroes the slots and their hidden states: no slot is live, and each reads the trash
    /// table until the host takes it. Once, before any step.
    pub fn clear(&self, gpu: &mut Gpu) -> Result<()> {
        gpu.zero(&Self::ints(&self.slots, 0, 1, self.slots.bytes / 4))?;
        gpu.zero(&self.hidden(self.capacity))
    }

    pub fn write(&self, gpu: &mut Gpu, index: usize, slot: Slot) -> Result<()> {
        assert!(index < self.capacity, "slot {index} of {}", self.capacity);
        let ptr = self.slots.ptr + (index * size_of::<Slot>()) as u64;
        gpu.upload(&Tensor { ptr, dtype: DType::I32, batch: 1, rows: 1, cols: size_of::<Slot>() / size_of::<i32>(), halo: 0 }, &[slot])
    }

    /// Starts or stops a slot's generating, leaving the rest of it as it is.
    pub fn set_live(&self, gpu: &mut Gpu, index: usize, live: bool) -> Result<()> {
        let ptr = self.slots.ptr + (index * size_of::<Slot>()) as u64;
        gpu.upload(&Tensor { ptr, dtype: DType::I32, batch: 1, rows: 1, cols: 1, halo: 0 }, &[i32::from(live)])
    }

    /// Sets whether a slot is kept from sampling the end code, from its next row on.
    pub fn set_open(&self, gpu: &mut Gpu, index: usize, open: bool) -> Result<()> {
        let ptr = self.slots.ptr + (index * size_of::<Slot>() + std::mem::offset_of!(Slot, open)) as u64;
        gpu.upload(&Tensor { ptr, dtype: DType::I32, batch: 1, rows: 1, cols: 1, halo: 0 }, &[i32::from(open)])
    }

    /// Sets the rows a slot may record, from its next row on.
    pub fn set_cap(&self, gpu: &mut Gpu, index: usize, cap: usize) -> Result<()> {
        let ptr = self.slots.ptr + (index * size_of::<Slot>() + std::mem::offset_of!(Slot, cap)) as u64;
        gpu.upload(&Tensor { ptr, dtype: DType::I32, batch: 1, rows: 1, cols: 1, halo: 0 }, &[cap as i32])
    }

    /// Sets how hard a slot's tags steer its sampling from its next row on.
    pub fn set_guidance(&self, gpu: &mut Gpu, index: usize, guidance: f32) -> Result<()> {
        let ptr = self.slots.ptr + (index * size_of::<Slot>() + std::mem::offset_of!(Slot, guidance)) as u64;
        gpu.upload(&Tensor { ptr, dtype: DType::F32, batch: 1, rows: 1, cols: 1, halo: 0 }, &[guidance])
    }

    /// Queues a copy of the first `rows` rows a slot recorded, 8 codes a row.
    pub fn read_rows_later(&self, gpu: &mut Gpu, slot: usize, into: &mut Pinned<i32>, rows: usize) -> Result<()> {
        let ptr = self.record.ptr + (slot * self.max_rows * CODEBOOKS * size_of::<i32>()) as u64;
        gpu.read_later(ptr, into, rows * CODEBOOKS)
    }

    /// Queues a copy of the first `count` slots as they are after the steps queued so far.
    pub fn read_later(&self, gpu: &mut Gpu, into: &mut Pinned<Slot>, count: usize) -> Result<()> {
        gpu.read_later(self.slots.ptr, into, count)
    }

    /// Writes the text rows a step takes along, after its `slots` slots' rows. They are the
    /// host's, so they are no part of the step's graph: queued before it, they are there when
    /// it runs, and the step itself writes only the slots' rows.
    pub fn fill(&self, gpu: &mut Gpu, slots: usize, fill: &[FillRow]) -> Result<()> {
        let column = |pick: fn(&FillRow) -> i32| fill.iter().map(pick).collect::<Vec<_>>();
        let values = [
            column(|row| row.token),
            fill.iter().flat_map(|row| row.codes).collect(),
            column(|row| row.prefix_table),
            column(|row| row.prefix_length),
            column(|row| row.own_table),
            column(|row| row.position),
            column(|row| row.prefix_length + row.position),
            column(|row| row.target.map_or(-1, |slot| slot as i32)),
        ];
        for (index, values) in values.iter().enumerate().filter(|_| !fill.is_empty()) {
            let cols = values.len() / fill.len();
            gpu.upload(&Self::ints(&self.columns[index], slots, fill.len(), cols), values)?;
        }
        Ok(())
    }

    /// One decode step over the first `slots` slots with the `fill` text rows `fill` wrote
    /// after them: launches only, at addresses that depend on nothing but the two counts, so
    /// it can be captured once and replayed. With `adapting`, the rows it lists run with their
    /// adapters. With `head`, returns what the word pointer reads:
    /// each slot's query and each text row's key, which stay until the next pass on this device.
    pub fn pass(&self, gpu: &mut Gpu, network: &Network, head: Option<&PointerHead>, pool: &Pool, slots: usize, fill: usize, adapting: Option<(Adapting, usize)>) -> Result<Option<Tensor>> {
        let rows = slots + fill;
        assert!(slots <= self.capacity && slots % ROW_STEP == 0 && fill % ROW_STEP == 0, "a step of {slots} slots and {fill} text rows");
        let mark = gpu.mark();
        let logits = logits(gpu, network, &self.hidden(slots))?;
        self.draw(gpu, &logits, slots)?;
        let index = RowIndex {
            prefix_table: self.columns[2].ptr,
            prefix_length: self.columns[3].ptr,
            own_table: self.columns[4].ptr,
            position: self.columns[5].ptr,
            rotary: self.columns[6].ptr,
            rows: rows as i32,
        };
        let tokens = Self::ints(&self.columns[TOKENS], 0, rows, 1);
        let codes = Self::ints(&self.columns[CODES], 0, rows, CODEBOOKS);
        let (hidden, kept) = layers(gpu, network, pool, &Rows { tokens: &tokens, codes: &codes, index }, adapting)?;
        let keep = KeepParams { input: hidden.ptr, output: self.hidden.ptr, target: 0, rows: slots as i32, width: HIDDEN as i32 };
        gpu.launch("codeclm_keep", blocks(slots * HIDDEN), 256, keep)?;
        // After the slots' own rows, so a text's last token wins over the row its slot fed.
        if fill > 0 {
            let last = KeepParams {
                input: hidden.row(slots as isize),
                target: self.columns[TARGET].ptr + (slots * size_of::<i32>()) as u64,
                rows: fill as i32,
                ..keep
            };
            gpu.launch("codeclm_keep", blocks(fill * HIDDEN), 256, last)?;
        }
        let pointed = head.map(|head| head.run(gpu, &kept, slots)).transpose()?;
        gpu.release(mark);
        Ok(pointed)
    }

    /// Samples the first `slots` slots' next rows from `logits`, fp32 `[slots, 8 × 1026]`,
    /// records them and writes the rows the slots feed the pass.
    pub(super) fn draw(&self, gpu: &mut Gpu, logits: &Tensor, slots: usize) -> Result<()> {
        gpu.launch("codeclm_sample", [slots as u32, CODEBOOKS as u32, 1], 256, SampleParams { slots: self.slots.ptr, logits: logits.ptr, sampled: self.sampled.ptr })?;
        let advance = AdvanceParams {
            slots: self.slots.ptr,
            sampled: self.sampled.ptr,
            record: self.record.ptr,
            rows: std::array::from_fn(|column| self.columns[column].ptr),
            count: slots as i32,
            max_rows: self.max_rows as i32,
            max_position: (TABLE_PAGES * PAGE - 1) as i32,
        };
        gpu.launch("codeclm_advance", blocks(slots), 256, advance)
    }

    /// A slot's first `count` recorded rows.
    #[cfg(test)]
    pub(super) fn recorded(&self, gpu: &mut Gpu, slot: usize, count: usize) -> Result<Vec<i32>> {
        let ptr = self.record.ptr + (slot * self.max_rows * CODEBOOKS * size_of::<i32>()) as u64;
        gpu.download(&Tensor { ptr, dtype: DType::I32, batch: 1, rows: count, cols: CODEBOOKS, halo: 0 })
    }

    /// The slots as they are now.
    #[cfg(test)]
    pub(super) fn slots(&self, gpu: &mut Gpu) -> Result<Vec<Slot>> {
        let raw: Vec<i32> = gpu.download(&Self::ints(&self.slots, 0, 1, self.slots.bytes / 4))?;
        // SAFETY: a `Slot` is fourteen 4-byte numbers, any bits of which are valid.
        Ok(raw.chunks_exact(size_of::<Slot>() / 4).map(|slot| unsafe { std::ptr::read_unaligned(slot.as_ptr().cast::<Slot>()) }).collect())
    }

    /// The codes of the windows `list` names, int32 `[windows, 3]` of (slot, first frame,
    /// frames), for the codec, each padded to `frames` by repeating its last frame: int32
    /// `[windows × frames, 8]` in the arena.
    pub fn frames(&self, gpu: &mut Gpu, list: &Tensor, frames: usize) -> Result<Tensor> {
        let output = gpu.alloc(DType::I32, 1, list.rows * frames, CODEBOOKS, 0);
        let params = FramesParams {
            record: self.record.ptr,
            windows: list.ptr,
            output: output.ptr,
            count: list.rows as i32,
            frames: frames as i32,
            max_rows: self.max_rows as i32,
        };
        gpu.launch("codeclm_frames", blocks(output.elements()), 256, params)?;
        Ok(output)
    }
}
