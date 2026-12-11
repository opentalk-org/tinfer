use cudarc::driver::result::stream::StreamKind;
use cudarc::driver::{result, sys};

use super::blas::{Blas, Product};
use super::driver;
use super::graph::Side;
use super::kernels::Kernels;
use super::memory::{Arena, DType, Mark, Tensor};
use super::profile::Profile;
use crate::{Error, Result};

/// A device's primary context, made current on the calling thread before any CUDA call.
#[derive(Clone, Copy)]
pub struct Context(sys::CUcontext);

// SAFETY: a CUDA context may be made current on any thread; every use binds it first.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub fn primary(ordinal: usize) -> Result<Self> {
        driver(result::init())?;
        let device = driver(result::device::get(ordinal as i32))?;
        // Host threads sleep while they wait for the device rather than spin a core: the CPU
        // they would take phonemizes text meanwhile.
        let flags = sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC as u32;
        driver(unsafe { sys::cuDevicePrimaryCtxSetFlags_v2(device, flags) }.result())?;
        let context = driver(unsafe { result::primary_ctx::retain(device) })?;
        let context = Self(context);
        context.bind()?;
        Ok(context)
    }

    pub fn bind(&self) -> Result<()> {
        driver(unsafe { result::ctx::set_current(self.0) })
    }
}

/// Everything a forward pass needs: kernels, cuBLASLt, and the activation arena, on one stream.
/// While the arena is planning, launches are skipped and only allocations are measured.
pub struct Gpu {
    pub context: Context,
    /// Streaming multiprocessors, for kernels that size their tiles to fill the device.
    pub multiprocessors: usize,
    pub(super) stream: sys::CUstream,
    pub(super) side: Side,
    kernels: Kernels,
    blas: Blas,
    arena: Arena,
    pub(super) profile: Option<Profile>,
}

// SAFETY: the stream and library handles belong to `context`, which every entry point binds.
unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new(context: Context) -> Result<Self> {
        context.bind()?;
        let stream = driver(result::stream::create(StreamKind::NonBlocking))?;
        Self::on(context, stream)
    }

    /// A device whose work goes ahead of every `new` one's when both have kernels waiting:
    /// for the work a listener waits on, beside work that only has to keep up.
    pub fn urgent(context: Context) -> Result<Self> {
        context.bind()?;
        let mut stream = std::ptr::null_mut();
        let flags = sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32;
        // Lower numbers go first, and the driver clamps to the device's highest priority.
        driver(unsafe { sys::cuStreamCreateWithPriority(&mut stream, flags, i32::MIN) }.result())?;
        Self::on(context, stream)
    }

    fn on(context: Context, stream: sys::CUstream) -> Result<Self> {
        let mut device = 0;
        driver(unsafe { sys::cuCtxGetDevice(&mut device) }.result())?;
        let attribute = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
        let multiprocessors = driver(unsafe { result::device::get_attribute(device, attribute) })? as usize;
        Ok(Self {
            context,
            multiprocessors,
            stream,
            side: Side::new()?,
            kernels: Kernels::load()?,
            blas: Blas::new(context)?,
            arena: Arena::planning(),
            profile: None,
        })
    }

    /// Runs `pass` without launching anything to measure its peak, then reserves that much.
    pub fn reserve_for(&mut self, pass: impl FnOnce(&mut Self) -> Result<()>) -> Result<usize> {
        self.arena = Arena::planning();
        pass(self)?;
        let peak = self.arena.peak();
        self.arena = Arena::reserve(self.context, peak)?;
        Ok(peak)
    }

    /// Bytes the arena holds for activations.
    #[cfg(test)]
    pub fn reserved(&self) -> usize {
        self.arena.capacity()
    }

    pub fn is_planning(&self) -> bool {
        self.arena.is_planning()
    }

    pub fn alloc(&mut self, dtype: DType, batch: usize, rows: usize, cols: usize, halo: usize) -> Tensor {
        self.arena.alloc(dtype, batch, rows, cols, halo)
    }

    pub fn mark(&self) -> Mark {
        self.arena.mark()
    }

    pub fn release(&mut self, mark: Mark) {
        self.arena.release(mark)
    }

    pub fn launch<P: Copy>(&mut self, name: &'static str, grid: [u32; 3], block: u32, params: P) -> Result<()> {
        self.launch_as(name, || name.to_string(), grid, block, params)
    }

    /// `launch` for a kernel whose blocks wait on each other, so must all be resident at once.
    pub fn launch_resident<P: Copy>(&mut self, name: &'static str, grid: [u32; 3], block: u32, params: P) -> Result<()> {
        let blocks = grid.iter().map(|size| *size as usize).product();
        if !self.kernels.resident(name, blocks, block, self.multiprocessors)? {
            return Err(Error::Inference(format!("{name} needs {blocks} resident blocks, more than this GPU holds")));
        }
        self.launch(name, grid, block, params)
    }

    /// `launch`, profiled under `label()` rather than the kernel name, for kernels whose cost
    /// depends on more than their name.
    pub fn launch_as<P: Copy>(
        &mut self,
        name: &'static str,
        label: impl FnOnce() -> String,
        grid: [u32; 3],
        block: u32,
        params: P,
    ) -> Result<()> {
        if self.arena.is_planning() {
            return Ok(());
        }
        let start = self.profile.as_ref().map(|_| Profile::begin(self.stream)).transpose()?;
        self.kernels.launch(self.stream, name, grid, block, params)?;
        match (start, &mut self.profile) {
            (Some(start), Some(profile)) => profile.end(self.stream, label(), start),
            _ => Ok(()),
        }
    }

    pub fn product(&mut self, product: &Product) -> Result<()> {
        if self.arena.is_planning() {
            return Ok(());
        }
        let start = self.profile.as_ref().map(|_| Profile::begin(self.stream)).transpose()?;
        self.blas.run(self.stream, product)?;
        match (start, &mut self.profile) {
            (Some(start), Some(profile)) => {
                let label = format!("gemm {}x{}x{} batch {}", product.m, product.n, product.k, product.batch);
                profile.end(self.stream, label, start)
            }
            _ => Ok(()),
        }
    }

    /// Zeroes a tensor, halo included.
    pub fn zero(&mut self, tensor: &Tensor) -> Result<()> {
        if self.arena.is_planning() {
            return Ok(());
        }
        driver(unsafe { result::memset_d8_async(tensor.ptr, 0, tensor.bytes(), self.stream) })
    }

    /// Copies host data over a whole tensor, halo included, in stream order: on this stream, not
    /// the synchronous call's legacy stream, which a non-blocking stream does not wait for. From
    /// pageable memory the driver stages `data` before returning, so it may be freed after.
    pub fn upload<T: Copy>(&mut self, tensor: &Tensor, data: &[T]) -> Result<()> {
        assert_eq!(size_of_val(data), tensor.bytes(), "upload size differs from the tensor");
        if self.arena.is_planning() {
            return Ok(());
        }
        driver(unsafe { result::memcpy_htod_async(tensor.ptr, data, self.stream) })
    }

    pub fn download<T: Copy + Default>(&mut self, tensor: &Tensor) -> Result<Vec<T>> {
        assert_eq!(size_of::<T>(), tensor.dtype.size(), "download type differs from the tensor");
        let mut data = vec![T::default(); tensor.elements()];
        driver(unsafe { result::memcpy_dtoh_async(&mut data, tensor.ptr, self.stream) })?;
        self.synchronize()?;
        Ok(data)
    }

    pub(super) fn stream(&self) -> sys::CUstream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        driver(unsafe { result::stream::synchronize(self.stream) })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        self.side.destroy();
        unsafe { result::stream::destroy(self.stream) }.expect("destroy CUDA stream");
    }
}
