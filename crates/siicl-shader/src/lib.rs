//! The GPU's shader programs: the SASS decoder, the program header and the translation to SPIR-V.
//!
//! A port of siicl's Python modules `sass`, `nvshader`, `spirv` and `translate`, and of the
//! shader helpers of `gpuvk`. The Python modules are the reference: for the same program bytes
//! and options this crate emits byte-identical SPIR-V, with the same metadata, and the same error
//! text, since that text ends up in `boot.log`.

use std::fmt;

pub mod nvshader;
pub mod program;
pub mod sass;
#[doc(hidden)]
pub mod sassasm;
pub mod spirv;
pub mod translate;

/// An error, named by the Python exception class the reference raises in its place.
///
/// The runtime writes a failed translation to `boot.log` as `"{type}: {message}"`, the way Python
/// prints `f"{type(err).__name__}: {err}"`, so the class name is part of the behaviour:
/// `UnknownInstruction`, `Unsupported`, `ShaderError`, `ValueError`, `KeyError` and so on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// The Python class name, such as `"Unsupported"`.
    pub type_name: &'static str,
    /// What `str(err)` gives in Python.
    pub message: String,
}

impl Error {
    pub fn new(type_name: &'static str, message: impl Into<String>) -> Self {
        Self {
            type_name,
            message: message.into(),
        }
    }

    /// The decoder has no layout for this opcode or form (`sass.UnknownInstruction`).
    pub fn unknown_instruction(message: impl Into<String>) -> Self {
        Self::new("UnknownInstruction", message)
    }

    /// The translator can't express this instruction or form in SPIR-V (`translate.Unsupported`).
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new("Unsupported", message)
    }

    /// A program header that can't be read (`nvshader.ShaderError`).
    pub fn shader(message: impl Into<String>) -> Self {
        Self::new("ShaderError", message)
    }

    /// `"{type}: {message}"`, as the runtime writes it to `boot.log`.
    pub fn described(&self) -> String {
        format!("{}: {}", self.type_name, self.message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T, E = Error> = std::result::Result<T, E>;
