//! Page-locked host memory and stream events, for work the host hands to the device and
//! looks at later: a copy into page-locked memory is queued like a kernel, and an event tells
//! when everything queued before it is done.

use std::ffi::c_void;
use std::marker::PhantomData;

use cudarc::driver::{result, sys};

use super::device::{Context, Gpu};
use super::driver;
use crate::Result;

/// Host memory the device copies to and from without the host waiting.
pub struct Pinned<T> {
    ptr: *mut T,
    len: usize,
    context: Context,
    kind: PhantomData<T>,
}

// SAFETY: the allocation is plain memory owned by this value.
unsafe impl<T: Send> Send for Pinned<T> {}

impl<T: Copy> Pinned<T> {
    pub fn new(context: Context, len: usize) -> Result<Self> {
        context.bind()?;
        let ptr = driver(unsafe { result::malloc_host(len.max(1) * size_of::<T>(), 0) })?.cast::<T>();
        // SAFETY: the allocation holds `len` values, and zero bytes are valid for the plain
        // numbers and `repr(C)` structs of numbers this holds.
        unsafe { ptr.write_bytes(0, len) };
        Ok(Self { ptr, len, context, kind: PhantomData })
    }

    /// The values; whoever queued a copy into them waits for its event first.
    pub fn values(&self) -> &[T] {
        // SAFETY: `ptr` holds `len` initialized values for as long as `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        // SAFETY: as `values`, and `self` is borrowed exclusively.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        unsafe { result::free_host(self.ptr.cast::<c_void>()) }.expect("free page-locked memory");
    }
}

/// A point in a stream's queue.
pub struct Event {
    event: sys::CUevent,
    context: Context,
}

// SAFETY: the event belongs to `context`, which every use binds first.
unsafe impl Send for Event {}

impl Event {
    /// Blocks until everything queued before the event is done.
    pub fn wait(&self) -> Result<()> {
        self.context.bind()?;
        driver(unsafe { result::event::synchronize(self.event) })
    }

    pub fn done(&self) -> Result<bool> {
        self.context.bind()?;
        match unsafe { result::event::query(self.event) } {
            Ok(()) => Ok(true),
            Err(error) if error.0 == sys::cudaError_enum::CUDA_ERROR_NOT_READY => Ok(false),
            Err(error) => driver(Err(error)),
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        unsafe { result::event::destroy(self.event) }.expect("destroy CUDA event");
    }
}

impl Gpu {
    /// Queues a copy from `ptr` over the first `count` of `values`; they hold it once an
    /// event marked after this is done. Like a launch, nothing while the arena is only measured.
    pub fn read_later<T: Copy>(&mut self, ptr: sys::CUdeviceptr, values: &mut Pinned<T>, count: usize) -> Result<()> {
        if self.is_planning() {
            return Ok(());
        }
        driver(unsafe { result::memcpy_dtoh_async(&mut values.values_mut()[..count], ptr, self.stream()) })
    }

    /// An event at the end of what this stream has queued.
    pub fn mark_event(&mut self) -> Result<Event> {
        self.context.bind()?;
        let event = driver(result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        driver(unsafe { result::event::record(event, self.stream()) })?;
        Ok(Event { event, context: self.context })
    }

    /// Makes what this stream queues next wait for `event`, which another stream marked.
    pub fn after(&mut self, event: &Event) -> Result<()> {
        driver(unsafe { result::stream::wait_event(self.stream(), event.event, sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })
    }
}
