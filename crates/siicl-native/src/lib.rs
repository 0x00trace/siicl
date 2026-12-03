//! The C library (`siicl_gpu`) that the Python boot loads, until the rest of the runtime is in Rust
//! (milestone 4 stage 7): it runs the GPU's commands, draws on the host GPU and shows the frames.

pub mod guest;
