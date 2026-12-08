//! Rows of one width in device memory, for data a model keeps between steps (such as per-token
//! features a decoder reads window by window). The pool grows in pages: kernels reach a row
//! through a page table at a fixed address, so graphs captured once stay valid as it grows.
//! Ranges never cross pages, so a range is contiguous memory.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cudarc::driver::result;

use super::device::Context;
use super::driver;
use super::memory::Buffer;
use crate::Result;

/// The most pages a pool's table addresses.
const TABLE_PAGES: usize = 1024;

pub struct RowPool {
    context: Context,
    /// Floats per row.
    width: usize,
    page_rows: usize,
    /// Device `u64[TABLE_PAGES]`: each page's address, by page number.
    table: Buffer,
    pages: Mutex<Vec<Buffer>>,
    ranges: RowRanges,
}

/// What kernels need to address a pool's rows; graphs bake it in. Laid out as `RowTable` in
/// `kernels/cuda/rows.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowTable {
    pub table: u64,
    pub page_rows: u32,
    pub width: u32,
}

impl RowPool {
    pub fn new(context: Context, width: usize, page_rows: usize) -> Result<Self> {
        Ok(Self {
            context,
            width,
            page_rows,
            table: Buffer::new(context, TABLE_PAGES * size_of::<u64>())?,
            pages: Mutex::new(Vec::new()),
            ranges: RowRanges::new(page_rows),
        })
    }

    pub fn table(&self) -> RowTable {
        RowTable { table: self.table.ptr, page_rows: self.page_rows as u32, width: self.width as u32 }
    }

    /// How many ranges of `rows` rows the pool can hand out now, growing it by pages until it
    /// holds `wanted` of them, as far as device memory and the page table allow: running out of
    /// memory only stops the growth. Allocations up to the returned count always succeed.
    pub fn capacity(&self, rows: usize, wanted: usize) -> usize {
        assert!(rows > 0 && rows <= self.page_rows, "a range fits in one page");
        let mut pages = self.pages.lock().expect("row pool lock poisoned");
        while self.ranges.count(rows) < wanted && pages.len() < TABLE_PAGES && self.grow(&mut pages).is_ok() {}
        self.ranges.count(rows)
    }

    pub fn allocate(&self, count: usize) -> Rows {
        self.ranges.allocate(count)
    }

    /// Adds a page and publishes its address in the table, where kernels find it. Only rows of
    /// the new page point there, and none is handed out yet, so running graphs are unaffected.
    fn grow(&self, pages: &mut Vec<Buffer>) -> Result<()> {
        let page = pages.len();
        let buffer = Buffer::new(self.context, self.page_rows * self.width * size_of::<f32>())?;
        let slot = self.table.ptr + (page * size_of::<u64>()) as u64;
        driver(unsafe { result::memcpy_htod_sync(slot, &[buffer.ptr]) })?;
        pages.push(buffer);
        self.ranges.add_page(page);
        Ok(())
    }

    /// Reads `rows` back, `[count, width]`.
    #[cfg(test)]
    pub fn download(&self, rows: &Rows) -> Result<Vec<f32>> {
        let mut values = vec![0.0f32; rows.count * self.width];
        driver(unsafe { result::memcpy_dtoh_sync(&mut values, self.address(rows.start)) })?;
        Ok(values)
    }

    /// Writes `rows`, `[count, width]`.
    #[cfg(test)]
    pub fn upload(&self, rows: &Rows, values: &[f32]) -> Result<()> {
        assert_eq!(values.len(), rows.count * self.width, "values differ from the rows");
        driver(unsafe { result::memcpy_htod_sync(self.address(rows.start), values) })
    }

    #[cfg(test)]
    fn address(&self, row: usize) -> u64 {
        let pages = self.pages.lock().expect("row pool lock poisoned");
        pages[row / self.page_rows].ptr + ((row % self.page_rows) * self.width * size_of::<f32>()) as u64
    }
}

/// The pool's bookkeeping, on the host: free ranges as `start -> count`, in rows across all
/// pages, none crossing a page.
#[derive(Clone)]
pub struct RowRanges(Arc<Mutex<Free>>);

struct Free {
    ranges: BTreeMap<usize, usize>,
    page_rows: usize,
}

/// A range of rows, returned to its pool when dropped.
pub struct Rows {
    pub start: usize,
    pub count: usize,
    ranges: RowRanges,
}

impl RowRanges {
    pub fn new(page_rows: usize) -> Self {
        Self(Arc::new(Mutex::new(Free { ranges: BTreeMap::new(), page_rows })))
    }

    pub fn add_page(&self, page: usize) {
        let mut free = self.lock();
        let rows = free.page_rows;
        free.ranges.insert(page * rows, rows);
    }

    /// Ranges of `rows` rows the free list holds.
    fn count(&self, rows: usize) -> usize {
        self.lock().ranges.values().map(|available| available / rows).sum()
    }

    /// The first free range of `count` rows. Callers stay within the capacity they were told,
    /// so there always is one.
    pub fn allocate(&self, count: usize) -> Rows {
        let mut free = self.lock();
        let (start, available) = free
            .ranges
            .iter()
            .map(|(start, available)| (*start, *available))
            .find(|(_, available)| *available >= count)
            .expect("allocations stay within the reported capacity");
        free.ranges.remove(&start);
        if available > count {
            free.ranges.insert(start + count, available - count);
        }
        Rows { start, count, ranges: self.clone() }
    }

    /// Rows not owned by any range.
    #[cfg(test)]
    pub fn free_rows(&self) -> usize {
        self.lock().ranges.values().sum()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Free> {
        self.0.lock().expect("row pool lock poisoned")
    }
}

impl Free {
    /// Returns a range, merged with free neighbours in the same page.
    fn release(&mut self, mut start: usize, mut count: usize) {
        let page = start / self.page_rows;
        if let Some((&before, &length)) = self.ranges.range(..start).next_back()
            && before + length == start
            && before / self.page_rows == page
        {
            self.ranges.remove(&before);
            start = before;
            count += length;
        }
        if (start + count) / self.page_rows == page
            && let Some(length) = self.ranges.remove(&(start + count))
        {
            count += length;
        }
        self.ranges.insert(start, count);
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        self.ranges.lock().release(self.start, self.count);
    }
}
