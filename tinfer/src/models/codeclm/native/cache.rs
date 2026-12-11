//! The keys and values of every stream and voice, in pages of one pool. A stream or a voice
//! lists its pages in a table row; a kernel finds position `p` of table `t` in page
//! `tables[t][p / 64]` at offset `p % 64`. Pages are handed out and taken back on the host.

use crate::Result;
use crate::gpu::{Buffer, Context, DType, Gpu, Tensor};

use super::ops::Cache;
use super::{HEAD_DIM, KEY_HEADS, LAYERS};

/// Positions a page holds.
pub const PAGE: usize = 64;
/// Pages a table lists: 3072 positions, a unit's text and about two minutes of audio.
pub const TABLE_PAGES: usize = 48;
/// bf16 bytes of one layer's keys (or values) in a page.
const PAGE_BYTES: usize = KEY_HEADS * PAGE * HEAD_DIM * 2;

pub struct Pool {
    keys: Buffer,
    values: Buffer,
    tables: Buffer,
    pages: usize,
    table_rows: usize,
    free: Vec<u32>,
}

impl Pool {
    /// A pool of `pages` pages and `table_rows` tables, the last of which is the trash table:
    /// all its entries are page 0, where rows that pad a pass write and read.
    pub fn new(context: Context, pages: usize, table_rows: usize) -> Result<Self> {
        let size = LAYERS * pages * PAGE_BYTES;
        Ok(Self {
            keys: Buffer::new(context, size)?,
            values: Buffer::new(context, size)?,
            tables: Buffer::new(context, table_rows * TABLE_PAGES * size_of::<i32>())?,
            pages,
            table_rows,
            free: (1..pages as u32).rev().collect(),
        })
    }

    /// The pages `bytes` of device memory hold, keys and values together.
    pub fn pages_in(bytes: usize) -> usize {
        bytes / (2 * LAYERS * PAGE_BYTES)
    }

    /// Zeroes the tables, so every table is the trash table until listed, and the pages, as
    /// pad rows read the trash page before anything is written there. Once, before any pass.
    pub fn clear(&self, gpu: &mut Gpu) -> Result<()> {
        assert!(!gpu.is_planning(), "the pool is cleared on a reserved arena, which runs what it is asked");
        for buffer in [&self.keys, &self.values] {
            gpu.zero(&Tensor { ptr: buffer.ptr, dtype: DType::BF16, batch: 1, rows: 1, cols: buffer.bytes / 2, halo: 0 })?;
        }
        gpu.zero(&self.table(0, self.table_rows))
    }

    fn table(&self, row: usize, count: usize) -> Tensor {
        let ptr = self.tables.ptr + (row * TABLE_PAGES * size_of::<i32>()) as u64;
        Tensor { ptr, dtype: DType::I32, batch: 1, rows: count, cols: TABLE_PAGES, halo: 0 }
    }

    pub fn trash(&self) -> usize {
        self.table_rows - 1
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// What the kernels of layer `layer` address.
    pub fn layer(&self, layer: usize) -> Cache {
        let offset = (layer * self.pages * PAGE_BYTES) as u64;
        Cache { keys: self.keys.ptr + offset, values: self.values.ptr + offset, tables: self.tables.ptr, table_pages: TABLE_PAGES as i32 }
    }

    /// Takes `count` pages, or none when fewer are free.
    pub fn take(&mut self, count: usize) -> Option<Vec<u32>> {
        (count <= self.free.len()).then(|| self.free.split_off(self.free.len() - count))
    }

    pub fn give(&mut self, pages: Vec<u32>) {
        self.free.extend(pages);
    }

    /// Publishes the pages of table `row`, in position order, before the next pass reads them.
    pub fn list(&self, gpu: &mut Gpu, row: usize, pages: &[u32]) -> Result<()> {
        assert!(!gpu.is_planning(), "tables are listed on a reserved arena");
        assert!(row < self.trash() && pages.len() <= TABLE_PAGES, "table {row} with {} pages", pages.len());
        let mut entries = [0i32; TABLE_PAGES];
        for (entry, page) in entries.iter_mut().zip(pages) {
            *entry = *page as i32;
        }
        gpu.upload(&self.table(row, 1), &entries)
    }
}
