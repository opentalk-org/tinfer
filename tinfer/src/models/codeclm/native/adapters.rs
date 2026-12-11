//! Adapters kept on the device: low-rank additions to every layer's four matrices, in the
//! format of the weights themselves. Streams of one adapter read one copy of it; the adapter
//! unused longest makes room for a new one.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use super::adapt::{ADAPT_TILE, Adapting, Entry, MATRICES};
use super::{LAYERS, Network};
use crate::gpu::{Buffer, Context, DType, Gpu, Tensor, Weights};
use crate::{Error, Result};

/// Adapters kept at once.
pub const ADAPTERS: usize = 64;
/// A layer's matrices as an adapter file names them, in the order the pass adds to them.
const NAMES: [&str; MATRICES] = ["qkv", "o", "gu", "down"];

struct Loaded {
    name: String,
    weights: Weights,
    /// Takes running with it now; it stays while there are any.
    users: usize,
    used: u64,
}

pub struct Adapters {
    context: Context,
    /// `Entry` per adapter and matrix, and each adapter's rank, as the kernels read them.
    table: Buffer,
    ranks: Buffer,
    loaded: Vec<Option<Loaded>>,
    /// The largest rank an adapter may have: the captured steps keep room for it.
    rank: usize,
    /// Device memory the adapters may take together.
    budget: usize,
    clock: u64,
}

impl Adapters {
    pub fn new(context: Context, rank: usize, budget: usize) -> Result<Self> {
        assert_eq!(rank % ADAPT_TILE, 0, "the largest rank is a multiple of {ADAPT_TILE}");
        Ok(Self {
            context,
            table: Buffer::new(context, ADAPTERS * LAYERS * MATRICES * size_of::<Entry>())?,
            ranks: Buffer::new(context, ADAPTERS * size_of::<i32>())?,
            loaded: (0..ADAPTERS).map(|_| None).collect(),
            rank,
            budget,
            clock: 0,
        })
    }

    /// What the kernels of a pass read, with the pass's own lists of rows and their adapters.
    pub fn adapting(&self, order: u64, slots: u64, rows: u64) -> Adapting {
        Adapting { order, slots, rows, table: self.table.ptr, ranks: self.ranks.ptr, rank: self.rank as i32, matrices: (LAYERS * MATRICES) as i32 }
    }

    /// Whether the model takes adapters at all.
    pub fn enabled(&self) -> bool {
        self.rank > 0
    }

    pub fn hold(&mut self, adapter: usize) {
        self.loaded[adapter].as_mut().expect("an adapter in use is loaded").users += 1;
    }

    pub fn release(&mut self, adapter: usize) {
        self.loaded[adapter].as_mut().expect("an adapter in use is loaded").users -= 1;
    }

    /// Makes a removed adapter unfindable: takes that run with it finish with it, then it is
    /// the first to make room.
    pub fn forget(&mut self, name: &str) {
        for adapter in self.loaded.iter_mut().flatten().filter(|adapter| adapter.name == name) {
            adapter.name.clear();
            adapter.used = 0;
        }
    }

    /// Drops the adapter unused longest that no take runs with; false when there is none.
    /// Steps already queued may still read it, so they finish first.
    fn evict(&mut self, gpu: &mut Gpu) -> Result<bool> {
        let idle = self.loaded.iter().enumerate().filter_map(|(index, adapter)| Some((adapter.as_ref().filter(|adapter| adapter.users == 0)?.used, index)));
        let Some((_, index)) = idle.min() else { return Ok(false) };
        gpu.synchronize()?;
        self.loaded[index] = None;
        Ok(true)
    }

    /// The loaded adapter `name`, reading its file first when it is not loaded; none when
    /// there is no room for it until takes finish.
    pub fn get(&mut self, gpu: &mut Gpu, network: &Network, name: &str, path: &Path) -> Result<Option<usize>> {
        self.clock += 1;
        if let Some(index) = self.loaded.iter().position(|adapter| adapter.as_ref().is_some_and(|adapter| adapter.name == name)) {
            self.loaded[index].as_mut().expect("found above").used = self.clock;
            return Ok(Some(index));
        }
        let size = std::fs::metadata(path).map_err(|error| Error::Validation(format!("{}: {error}", path.display())))?.len() as usize;
        if size > self.budget {
            return Err(Error::Validation(format!("adapter {name} takes more than the memory adapters may have")));
        }
        let taken = |loaded: &[Option<Loaded>]| loaded.iter().flatten().map(|adapter| adapter.weights.bytes()).sum::<usize>();
        while taken(&self.loaded) + size > self.budget || self.loaded.iter().all(Option::is_some) {
            if !self.evict(gpu)? {
                return Ok(None);
            }
        }
        let index = self.loaded.iter().position(Option::is_none).expect("an adapter slot is free");
        let rank = check(path, &network.shapes(), self.rank)?;
        let weights = Weights::load(self.context, path)?;
        let entries = entries(&weights)?;
        let row = Tensor { ptr: self.table.ptr + (index * entries.len() * size_of::<Entry>()) as u64, dtype: DType::U64, batch: 1, rows: entries.len(), cols: 4, halo: 0 };
        gpu.upload(&row, &entries)?;
        let cell = Tensor { ptr: self.ranks.ptr + (index * size_of::<i32>()) as u64, dtype: DType::I32, batch: 1, rows: 1, cols: 1, halo: 0 };
        gpu.upload(&cell, &[rank as i32])?;
        self.loaded[index] = Some(Loaded { name: name.to_owned(), weights, users: 0, used: self.clock });
        Ok(Some(index))
    }
}

/// Every layer's matrices of an adapter whose file `check` passed.
fn entries(weights: &Weights) -> Result<Vec<Entry>> {
    let mut entries = Vec::with_capacity(LAYERS * MATRICES);
    for layer in 0..LAYERS {
        for part in NAMES {
            let name = format!("layers.{layer}.{part}");
            entries.push(Entry {
                a: weights.byte_matrix(&format!("{name}.a"))?.ptr,
                a_scale: weights.vector(&format!("{name}.a.scale"))?.ptr,
                b: weights.byte_matrix(&format!("{name}.b"))?.ptr,
                b_scale: weights.vector(&format!("{name}.b.scale"))?.ptr,
            });
        }
    }
    Ok(entries)
}

/// The rank of the adapter in `path`, when it has every layer's four matrices in the shapes
/// of the model's, `(in, out)` each, and a rank of at most `largest` that is a multiple of
/// 16, as the export pads it. Reads only the file's
/// header, so an upload is checked before anything is loaded.
pub fn check(path: &Path, shapes: &[(usize, usize); MATRICES], largest: usize) -> Result<usize> {
    let invalid = |reason: String| Error::Validation(format!("invalid adapter {}: {reason}", path.display()));
    let file = File::open(path).map_err(|error| invalid(error.to_string()))?;
    // SAFETY: an adapter's file is written once, before it is listed, and not changed after.
    let map = unsafe { Mmap::map(&file) }.map_err(|error| invalid(error.to_string()))?;
    let tensors = SafeTensors::deserialize(&map).map_err(|error| invalid(error.to_string()))?;
    let shape = |name: String, dtype: Dtype| {
        let view = tensors.tensor(&name).map_err(|_| invalid(format!("{name} is missing")))?;
        if view.dtype() != dtype {
            return Err(invalid(format!("{name} is {:?}, expected {dtype:?}", view.dtype())));
        }
        Ok(view.shape().to_vec())
    };
    let first = shape(format!("layers.0.{}.a", NAMES[0]), Dtype::I8)?;
    let [_, rank] = first[..] else { return Err(invalid("its matrices have two dimensions".into())) };
    if rank == 0 || rank > largest || rank % ADAPT_TILE != 0 {
        return Err(invalid(format!("its rank is {rank}; a rank is a multiple of {ADAPT_TILE} up to the model's adapter_rank, {largest}")));
    }
    for layer in 0..LAYERS {
        for (part, (inputs, outputs)) in NAMES.into_iter().zip(*shapes) {
            let name = format!("layers.{layer}.{part}");
            let fits = shape(format!("{name}.a"), Dtype::I8)? == [inputs, rank]
                && shape(format!("{name}.b"), Dtype::I8)? == [rank, outputs]
                && shape(format!("{name}.a.scale"), Dtype::F32)? == [rank]
                && shape(format!("{name}.b.scale"), Dtype::F32)? == [outputs];
            if !fits {
                return Err(invalid(format!("{name} does not fit the model")));
            }
        }
    }
    Ok(rank)
}
