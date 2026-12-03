//! The memory, surface, texture and warp rules (`translate.py` lines 1833-2293).

use crate::{Error, Result};

/// The operation of each quad lane of an FSWZADD mode: 0 a + b, 1 b - a, 2 a - b.
///
/// `pattern` is the mode as the disassembler prints it: eight letters, N or P.
pub fn fswzadd_lanes(pattern: &str) -> Result<[u8; 4]> {
    if pattern.chars().count() != 8 || pattern.chars().any(|c| c != 'N' && c != 'P') {
        return Err(Error::unsupported(format!("FSWZADD pattern {pattern}")));
    }
    let mode = pattern
        .chars()
        .enumerate()
        .fold(0u32, |mode, (k, c)| mode | (u32::from(c == 'N') << k));
    let low: [u8; 4] = std::array::from_fn(|i| ((mode >> (2 * i)) & 3) as u8);
    let high: [u8; 4] = std::array::from_fn(|i| [0, 2, 1, 3][((mode >> (6 - 2 * i)) & 3) as usize]);
    if low != high || low.contains(&3) {
        return Err(Error::unsupported(format!(
            "FSWZADD mode {mode:#04x}, read differently by hardware generations"
        )));
    }
    Ok(low)
}
