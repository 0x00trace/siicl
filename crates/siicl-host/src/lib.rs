//! What every part of siicl shares with the host: where output goes and the guard that keeps it out
//! of the repository ([`paths`]), PNG files ([`png`]) and Python's number formatting ([`pyfmt`]),
//! which output compared with the Python reference needs.

pub mod paths;
pub mod png;
pub mod pyfmt;
#[cfg(feature = "testkit")]
pub mod testkit;
