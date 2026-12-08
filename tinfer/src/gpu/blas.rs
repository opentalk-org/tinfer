use std::collections::HashMap;
use std::ffi::c_void;

use cudarc::cublaslt::{result, sys};
use cudarc::driver::sys::CUstream;

use super::Context;
use super::memory::{Buffer, DType};
use crate::{Error, Result};

const WORKSPACE_BYTES: usize = 32 << 20;
const TRANSPOSE: i32 = 1;

/// One operand of a product, column-major as cuBLASLt sees it. Row-major `[rows, cols]` data
/// with row stride `ld` is the column-major `cols × rows` matrix with leading dimension `ld`.
#[derive(Clone, Copy, Debug)]
pub struct Operand {
    pub ptr: u64,
    pub dtype: DType,
    pub ld: usize,
    /// Elements between batch items; 0 shares one matrix across the batch.
    pub stride: usize,
    pub transposed: bool,
}

/// `D = op(A) · op(B) (+ D when accumulating) (+ bias per row of D)`, `m × n` with inner size
/// `k`, over `batch` items.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub a: Operand,
    pub b: Operand,
    pub d: Operand,
    pub accumulate: bool,
    pub bias: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    sizes: [usize; 4],
    lds: [usize; 3],
    strides: [usize; 3],
    types: [DType; 3],
    transposed: [bool; 2],
    bias: bool,
}

struct Plan {
    desc: sys::cublasLtMatmulDesc_t,
    layouts: [sys::cublasLtMatrixLayout_t; 3],
    algo: sys::cublasLtMatmulAlgo_t,
}

/// cuBLASLt with descriptors and algorithms cached per product shape, so a repeated product
/// costs one call; repeated products are what a CUDA graph records.
pub struct Blas {
    handle: sys::cublasLtHandle_t,
    workspace: Buffer,
    plans: HashMap<Key, Plan>,
}

fn blas<T>(value: std::result::Result<T, cudarc::cublaslt::result::CublasError>) -> Result<T> {
    value.map_err(|error| Error::Inference(format!("cuBLASLt: {error:?}")))
}

fn data_type(dtype: DType) -> sys::cudaDataType {
    match dtype {
        DType::F16 => sys::cudaDataType::CUDA_R_16F,
        DType::BF16 => sys::cudaDataType::CUDA_R_16BF,
        DType::F32 => sys::cudaDataType::CUDA_R_32F,
        DType::I8 | DType::I32 | DType::U64 => unreachable!("integer products are not used"),
    }
}

fn layout(operand: &Operand, rows: usize, cols: usize, batch: usize) -> Result<sys::cublasLtMatrixLayout_t> {
    let layout = blas(result::create_matrix_layout(data_type(operand.dtype), rows as u64, cols as u64, operand.ld as i64))?;
    let count = batch as i32;
    let stride = operand.stride as i64;
    unsafe {
        blas(result::set_matrix_layout_attribute(
            layout,
            sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            (&raw const count).cast(),
            size_of::<i32>(),
        ))?;
        blas(result::set_matrix_layout_attribute(
            layout,
            sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            (&raw const stride).cast(),
            size_of::<i64>(),
        ))?;
    }
    Ok(layout)
}

fn set<T>(desc: sys::cublasLtMatmulDesc_t, attribute: sys::cublasLtMatmulDescAttributes_t, value: T) -> Result<()> {
    blas(unsafe { result::set_matmul_desc_attribute(desc, attribute, (&raw const value).cast(), size_of::<T>()) })
}

impl Blas {
    pub fn new(context: Context) -> Result<Self> {
        Ok(Self { handle: blas(result::create_handle())?, workspace: Buffer::new(context, WORKSPACE_BYTES)?, plans: HashMap::new() })
    }

    fn plan(&self, product: &Product) -> Result<Plan> {
        use sys::cublasLtMatmulDescAttributes_t as Attribute;
        let desc = blas(result::create_matmul_desc(sys::cublasComputeType_t::CUBLAS_COMPUTE_32F, sys::cudaDataType::CUDA_R_32F))?;
        set(desc, Attribute::CUBLASLT_MATMUL_DESC_TRANSA, if product.a.transposed { TRANSPOSE } else { 0 })?;
        set(desc, Attribute::CUBLASLT_MATMUL_DESC_TRANSB, if product.b.transposed { TRANSPOSE } else { 0 })?;
        if product.bias.is_some() {
            set(desc, Attribute::CUBLASLT_MATMUL_DESC_EPILOGUE, sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS)?;
            set(desc, Attribute::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, sys::cudaDataType::CUDA_R_32F)?;
        }
        let (a_rows, a_cols) = if product.a.transposed { (product.k, product.m) } else { (product.m, product.k) };
        let (b_rows, b_cols) = if product.b.transposed { (product.n, product.k) } else { (product.k, product.n) };
        let layouts = [
            layout(&product.a, a_rows, a_cols, product.batch)?,
            layout(&product.b, b_rows, b_cols, product.batch)?,
            layout(&product.d, product.m, product.n, product.batch)?,
        ];
        let preference = blas(result::create_matmul_pref())?;
        let workspace = WORKSPACE_BYTES as u64;
        unsafe {
            blas(result::set_matmul_pref_attribute(
                preference,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const workspace).cast(),
                size_of::<u64>(),
            ))?;
        }
        let heuristic = blas(unsafe {
            result::get_matmul_algo_heuristic(self.handle, desc, layouts[0], layouts[1], layouts[2], layouts[2], preference)
        });
        blas(unsafe { result::destroy_matmul_pref(preference) })?;
        let heuristic = heuristic.map_err(|_| Error::Inference(format!("cuBLASLt has no algorithm for {product:?}")))?;
        Ok(Plan { desc, layouts, algo: heuristic.algo })
    }

    pub fn run(&mut self, stream: CUstream, product: &Product) -> Result<()> {
        let key = Key {
            sizes: [product.m, product.n, product.k, product.batch],
            lds: [product.a.ld, product.b.ld, product.d.ld],
            strides: [product.a.stride, product.b.stride, product.d.stride],
            types: [product.a.dtype, product.b.dtype, product.d.dtype],
            transposed: [product.a.transposed, product.b.transposed],
            bias: product.bias.is_some(),
        };
        if !self.plans.contains_key(&key) {
            let plan = self.plan(product)?;
            self.plans.insert(key, plan);
        }
        let plan = &self.plans[&key];
        if let Some(bias) = product.bias {
            set(plan.desc, sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias)?;
        }
        let alpha = 1.0_f32;
        let beta = if product.accumulate { 1.0_f32 } else { 0.0 };
        let d = product.d.ptr as *mut c_void;
        blas(unsafe {
            result::matmul(
                self.handle,
                plan.desc,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                product.a.ptr as *const c_void,
                plan.layouts[0],
                product.b.ptr as *const c_void,
                plan.layouts[1],
                d,
                plan.layouts[2],
                d,
                plan.layouts[2],
                &raw const plan.algo,
                self.workspace.ptr as *mut c_void,
                WORKSPACE_BYTES,
                stream.cast(),
            )
        })
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        for plan in self.plans.values() {
            unsafe {
                result::destroy_matmul_desc(plan.desc).expect("destroy matmul descriptor");
                for layout in plan.layouts {
                    result::destroy_matrix_layout(layout).expect("destroy matrix layout");
                }
            }
        }
        unsafe { result::destroy_handle(self.handle) }.expect("destroy cuBLASLt handle");
    }
}
