//! The TINF voice file: named tensors, little-endian. After the magic `TINF` and an int32
//! count, each tensor is an int32 name length, the name, an int32 type (0 fp16, 1 fp32,
//! 2 int32, 3 int64, 4 bool), an int32 rank, int64 dimensions, and the data.

use std::collections::HashMap;

pub(super) struct Tensor<'a> {
    dtype: i32,
    bytes: &'a [u8],
}

/// The named tensors of a TINF file; none when `bytes` is not one.
pub(super) fn tensors(bytes: &[u8]) -> Option<HashMap<&str, Tensor<'_>>> {
    let mut at = 0;
    let mut take = |length: usize| {
        let slice = bytes.get(at..at + length)?;
        at += length;
        Some(slice)
    };
    if take(4)? != b"TINF" {
        return None;
    }
    let count = i32::from_le_bytes(take(4)?.try_into().ok()?);
    let mut tensors = HashMap::new();
    for _ in 0..count {
        let name_length = usize::try_from(i32::from_le_bytes(take(4)?.try_into().ok()?)).ok()?;
        let name = std::str::from_utf8(take(name_length)?).ok()?;
        let dtype = i32::from_le_bytes(take(4)?.try_into().ok()?);
        let rank = usize::try_from(i32::from_le_bytes(take(4)?.try_into().ok()?)).ok()?;
        let mut elements = 1usize;
        for _ in 0..rank {
            elements = elements.checked_mul(usize::try_from(i64::from_le_bytes(take(8)?.try_into().ok()?)).ok()?)?;
        }
        let width = [2, 4, 4, 8, 1].get(usize::try_from(dtype).ok()?)?;
        tensors.insert(name, Tensor { dtype, bytes: take(elements.checked_mul(*width)?)? });
    }
    Some(tensors)
}

pub(super) fn floats(tensor: &Tensor) -> Option<Vec<f32>> {
    match tensor.dtype {
        0 => Some(
            tensor
                .bytes
                .chunks_exact(2)
                .map(|value| half::f16::from_le_bytes(value.try_into().expect("two-byte chunk")).to_f32())
                .collect(),
        ),
        1 => Some(tensor.bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().expect("four-byte chunk"))).collect()),
        _ => None,
    }
}

pub(super) fn integers(tensor: &Tensor) -> Option<Vec<i32>> {
    (tensor.dtype == 2)
        .then(|| tensor.bytes.chunks_exact(4).map(|value| i32::from_le_bytes(value.try_into().expect("four-byte chunk"))).collect())
}
