use std::collections::HashMap;
use std::ffi::{CString, c_void};

use cudarc::driver::{result, sys};

use super::driver;
use crate::{Error, Result};

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// The kernels of every module in `kernels/cuda/`, found by their `extern "C"` names.
pub struct Kernels {
    modules: Vec<sys::CUmodule>,
    functions: HashMap<&'static str, sys::CUfunction>,
}

impl Kernels {
    pub fn load() -> Result<Self> {
        let modules = MODULES
            .iter()
            .map(|(_, image)| driver(unsafe { result::module::load_data(image.as_ptr().cast()) }))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { modules, functions: HashMap::new() })
    }

    fn function(&mut self, name: &'static str) -> Result<sys::CUfunction> {
        if let Some(function) = self.functions.get(name) {
            return Ok(*function);
        }
        let symbol = CString::new(name).expect("kernel names contain no NUL");
        let function = self
            .modules
            .iter()
            .find_map(|module| unsafe { result::module::get_function(*module, symbol.clone()) }.ok())
            .ok_or_else(|| Error::Inference(format!("kernel {name} is not compiled in")))?;
        self.functions.insert(name, function);
        Ok(function)
    }

    /// Whether a grid of `blocks` blocks of `threads` fits on the device at once, as kernels that
    /// wait on each other need.
    pub fn resident(&mut self, name: &'static str, blocks: usize, threads: u32, multiprocessors: usize) -> Result<bool> {
        let function = self.function(name)?;
        let mut per_multiprocessor = 0;
        driver(unsafe { sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut per_multiprocessor, function, threads as i32, 0) }.result())?;
        Ok(per_multiprocessor as usize * multiprocessors >= blocks)
    }

    /// Launches `name` with its parameters passed as one struct, which the kernel declares
    /// with the identical `#[repr(C)]` layout.
    pub fn launch<P: Copy>(&mut self, stream: sys::CUstream, name: &'static str, grid: [u32; 3], block: u32, params: P) -> Result<()> {
        let function = self.function(name)?;
        let mut params = params;
        let mut arguments = [(&raw mut params).cast::<c_void>()];
        driver(unsafe { result::launch_kernel(function, (grid[0], grid[1], grid[2]), (block, 1, 1), 0, stream, &mut arguments) })
    }
}

impl Drop for Kernels {
    fn drop(&mut self) {
        for module in &self.modules {
            unsafe { result::module::unload(*module) }.expect("unload kernel module");
        }
    }
}
