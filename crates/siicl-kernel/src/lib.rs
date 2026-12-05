//! The kernel siicl runs a game's process on: its address space, the loader that places the
//! modules, the kernel objects and the boot log. The scheduler, the SVCs and the services build on
//! these. A port of the reference's \`siicl.addrspace\`, \`siicl.loader\` and \`siicl.kernel\`.

pub mod addrspace;
pub mod bootlog;
pub mod kernel;
pub mod loader;
pub mod objects;
