//! Readers for the formats of a dump: NUP containers ([`nup`]), LZ4 blocks ([`lz4`]), NSO
//! executables ([`nso`]) and their ZBIC segments ([`zbic`]), NPDM process descriptors ([`npdm`]),
//! the romfs image a game reads ([`romfs`]) and the modules' dynamic symbols ([`symbols`]).

pub mod lz4;
pub mod npdm;
pub mod nso;
pub mod nup;
pub mod romfs;
pub mod symbols;
#[cfg(feature = "testkit")]
pub mod testkit;
pub mod zbic;
