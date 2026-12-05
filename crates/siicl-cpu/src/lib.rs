//! Runs AArch64 guest code on dynarmic, through siicl's C interface (native/siicl_dynarmic.h),
//! which build.rs builds and links into the crate.
//!
//! A [`Machine`] holds a guest address space and the exclusive monitor that its cores share. Each
//! [`Core`] is one AArch64 CPU; cores of one machine can run at the same time on different host
//! threads. A run borrows its machine, so that nothing maps, protects or writes guest memory while
//! a core runs, as the C interface requires. Reading guest memory while a core runs is allowed, as
//! in the C interface; a read that races a store by guest code may see part of the store.
//!
//! The instruction budget is counted in dynarmic's ticks, one for each instruction. dynarmic checks
//! the budget between blocks of translated code, so a run can go past the budget to the end of a
//! block; [`Core::ticks`] says how many instructions the last run executed. A run that ends at an
//! exception is charged its whole block, and one that ends at a data fault is charged nothing.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::ptr::NonNull;
use std::sync::Arc;

mod ffi;
#[cfg(feature = "testkit")]
pub mod testkit;

/// Page permissions, with the C interface's values (which are Unicorn's).
pub const READ: u32 = 1;
pub const WRITE: u32 = 2;
pub const EXECUTE: u32 = 4;

/// The size of a guest page: mappings are made of whole pages.
pub const PAGE: u64 = 0x1000;

/// The budget of a run without a limit.
const UNLIMITED: u64 = 1 << 62;

/// The C interface's stop reasons (SD_* in siicl_dynarmic.h).
const SD_LIMIT: u32 = 0;
const SD_SVC: u32 = 1;
const SD_FAULT: u32 = 2;
const SD_UNDEFINED: u32 = 3;
const SD_BREAK: u32 = 4;
const SD_FALLBACK: u32 = 6;
const SD_HALTED: u32 = 7;

/// The version of the C library and of dynarmic.
pub fn version() -> &'static str {
    // SAFETY: sd_version returns a static NUL-terminated string.
    unsafe { CStr::from_ptr(ffi::sd_version()) }
        .to_str()
        .unwrap_or("?")
}

/// What the C library refused, or a request it can't take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A range that isn't whole pages.
    NotPages { address: u64, size: u64 },
    /// The page tables of a machine could not be reserved.
    Machine { cores: u32, address_bits: u32 },
    /// A processor id past the machine's core count, or one that another core has.
    Core(u32),
    /// A range that isn't in the address space.
    Map { address: u64, size: u64 },
    /// A range that isn't all mapped.
    Protect { address: u64, size: u64 },
    /// A range that isn't in the address space.
    Unmap { address: u64, size: u64 },
    /// A read or a write of guest memory that isn't all mapped.
    GuestMemory {
        write: bool,
        address: u64,
        size: u64,
    },
    /// Host memory for a mapping could not be allocated.
    HostMemory { size: u64, reason: String },
    /// A run with a limit of no instructions.
    ZeroLimit,
    /// A run with a limit on a core that counts no instructions.
    Uncounted,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotPages { address, size } => {
                write!(f, "range {address:#x}+{size:#x} is not whole pages")
            }
            Error::Machine {
                cores,
                address_bits,
            } => {
                write!(
                    f,
                    "cannot create a machine with {cores} cores and {address_bits} address bits"
                )
            }
            Error::Core(id) => write!(f, "cannot create core {id}"),
            Error::Map { address, size } => write!(f, "cannot map {address:#x}+{size:#x}"),
            Error::Protect { address, size } => {
                write!(
                    f,
                    "cannot protect {address:#x}+{size:#x}: not all of it is mapped"
                )
            }
            Error::Unmap { address, size } => write!(f, "cannot unmap {address:#x}+{size:#x}"),
            Error::GuestMemory {
                write,
                address,
                size,
            } => {
                let verb = if *write { "write" } else { "read" };
                write!(
                    f,
                    "cannot {verb} {size:#x} bytes at {address:#x}: not mapped"
                )
            }
            Error::HostMemory { size, reason } => {
                write!(
                    f,
                    "cannot allocate {size:#x} bytes of host memory: {reason}"
                )
            }
            Error::ZeroLimit => write!(f, "limit must be positive"),
            Error::Uncounted => {
                write!(
                    f,
                    "this core counts no instructions; create it with count_ticks for a limit"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

fn check_pages(address: u64, size: u64) -> Result<(), Error> {
    if !address.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
        return Err(Error::NotPages { address, size });
    }
    Ok(())
}

/// Zeroed host memory for guest pages to map onto. It is page-aligned, and the host commits its
/// pages only as they are touched.
pub struct HostMemory(memmap2::MmapMut);

impl HostMemory {
    pub fn new(size: u64) -> Result<Self, Error> {
        let len = usize::try_from(size).map_err(|_| Error::HostMemory {
            size,
            reason: "larger than the address space".into(),
        })?;
        memmap2::MmapMut::map_anon(len)
            .map(HostMemory)
            .map_err(|err| Error::HostMemory {
                size,
                reason: err.to_string(),
            })
    }

    /// The first byte. It stays where it is when the `HostMemory` moves.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }

    pub fn len(&self) -> u64 {
        self.0.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

struct MachineHandle(NonNull<ffi::sd_machine>);

// SAFETY: the C library's machine may be used from any thread. The calls that change its pages
// take `&mut Machine` and a run takes `&Machine`, so they never overlap.
unsafe impl Send for MachineHandle {}
unsafe impl Sync for MachineHandle {}

impl Drop for MachineHandle {
    fn drop(&mut self) {
        // SAFETY: every core holds the handle, so the machine has no cores left.
        unsafe { ffi::sd_machine_destroy(self.0.as_ptr()) }
    }
}

/// A guest address space and the cores that run in it.
pub struct Machine {
    handle: Arc<MachineHandle>,
    /// The memory that [`Machine::map`] allocated, kept until the machine is dropped.
    memory: Vec<HostMemory>,
    cores_made: u32,
}

impl Machine {
    /// A machine with a guest address space of `address_bits` bits (39 for a game), for at most
    /// `cores` cores.
    pub fn new(cores: u32, address_bits: u32) -> Result<Self, Error> {
        // SAFETY: plain values in; a null machine is handled.
        let machine = unsafe { ffi::sd_machine_create(address_bits, cores) };
        let handle = NonNull::new(machine).ok_or(Error::Machine {
            cores,
            address_bits,
        })?;
        Ok(Machine {
            handle: Arc::new(MachineHandle(handle)),
            memory: Vec::new(),
            cores_made: 0,
        })
    }

    fn raw(&self) -> *mut ffi::sd_machine {
        self.handle.0.as_ptr()
    }

    /// A new core, with the next processor id after those of the cores made before it.
    ///
    /// With `count_ticks`, [`Core::run`] with a limit stops after about that many instructions, as
    /// the repeatable mode needs. Without it, a run ends only at a stop or at [`Halter::halt`]
    /// from another thread, as real-time play needs. dynarmic supports one or the other on a core.
    pub fn core(&mut self, count_ticks: bool) -> Result<Core, Error> {
        self.core_with_id(self.cores_made, count_ticks)
    }

    /// A new core with the given processor id, which must be below the machine's core count and
    /// unused by its other cores.
    pub fn core_with_id(&mut self, processor_id: u32, count_ticks: bool) -> Result<Core, Error> {
        // SAFETY: the machine is alive; the C library checks the processor id.
        let core = unsafe { ffi::sd_core_create(self.raw(), processor_id, i32::from(count_ticks)) };
        let core = NonNull::new(core).ok_or(Error::Core(processor_id))?;
        self.cores_made += 1;
        Ok(Core {
            handle: Arc::new(CoreHandle {
                core,
                _machine: Arc::clone(&self.handle),
            }),
            processor_id,
            count_ticks,
            ticks: 0,
        })
    }

    /// Map guest pages onto host memory.
    ///
    /// # Safety
    ///
    /// `host` must point to `size` bytes of readable and writable memory that stay allocated, and
    /// that nothing else frees or reuses, while the pages are mapped or the machine lives. Guest
    /// code and [`Machine::write`] write through it whatever the guest permissions are.
    pub unsafe fn map_host(
        &mut self,
        address: u64,
        size: u64,
        perm: u32,
        host: *mut u8,
    ) -> Result<(), Error> {
        check_pages(address, size)?;
        // SAFETY: the caller keeps host valid; no core runs while self is borrowed mutably.
        if unsafe { ffi::sd_map(self.raw(), address, size, perm, host.cast::<c_void>()) } != 0 {
            return Err(Error::Map { address, size });
        }
        Ok(())
    }

    /// Map new zeroed host memory at `address`, and return where it is on the host. The memory
    /// lives as long as the machine, also after the pages are unmapped.
    pub fn map(&mut self, address: u64, size: u64, perm: u32) -> Result<*mut u8, Error> {
        check_pages(address, size)?;
        let mut memory = HostMemory::new(size)?;
        let host = memory.as_mut_ptr();
        // SAFETY: the memory is size bytes and is kept in self.memory until the machine drops.
        unsafe { self.map_host(address, size, perm, host)? };
        self.memory.push(memory);
        Ok(host)
    }

    pub fn protect(&mut self, address: u64, size: u64, perm: u32) -> Result<(), Error> {
        check_pages(address, size)?;
        // SAFETY: no core runs while self is borrowed mutably.
        if unsafe { ffi::sd_protect(self.raw(), address, size, perm) } != 0 {
            return Err(Error::Protect { address, size });
        }
        Ok(())
    }

    pub fn unmap(&mut self, address: u64, size: u64) -> Result<(), Error> {
        check_pages(address, size)?;
        // SAFETY: no core runs while self is borrowed mutably.
        if unsafe { ffi::sd_unmap(self.raw(), address, size) } != 0 {
            return Err(Error::Unmap { address, size });
        }
        Ok(())
    }

    /// Read guest memory whatever its permissions.
    pub fn read_into(&self, address: u64, out: &mut [u8]) -> Result<(), Error> {
        let size = out.len() as u64;
        // SAFETY: out is size writable bytes.
        if unsafe { ffi::sd_read(self.raw(), address, out.as_mut_ptr().cast::<c_void>(), size) }
            != 0
        {
            return Err(Error::GuestMemory {
                write: false,
                address,
                size,
            });
        }
        Ok(())
    }

    pub fn read(&self, address: u64, size: usize) -> Result<Vec<u8>, Error> {
        let mut out = vec![0; size];
        self.read_into(address, &mut out)?;
        Ok(out)
    }

    pub fn read_u32(&self, address: u64) -> Result<u32, Error> {
        let mut out = [0; 4];
        self.read_into(address, &mut out)?;
        Ok(u32::from_le_bytes(out))
    }

    pub fn read_u64(&self, address: u64) -> Result<u64, Error> {
        let mut out = [0; 8];
        self.read_into(address, &mut out)?;
        Ok(u64::from_le_bytes(out))
    }

    /// Write guest memory whatever its permissions. A write to a page that can be executed makes
    /// every core translate the code in the range again.
    pub fn write(&mut self, address: u64, data: &[u8]) -> Result<(), Error> {
        let size = data.len() as u64;
        // SAFETY: data is size readable bytes; no core runs while self is borrowed mutably.
        if unsafe { ffi::sd_write(self.raw(), address, data.as_ptr().cast::<c_void>(), size) } != 0
        {
            return Err(Error::GuestMemory {
                write: true,
                address,
                size,
            });
        }
        Ok(())
    }
}

struct CoreHandle {
    core: NonNull<ffi::sd_core>,
    /// Keeps the machine alive until its last core is destroyed.
    _machine: Arc<MachineHandle>,
}

// SAFETY: sd_halt may be called from any thread. Every other call goes through `Core`, whose
// methods that change the core take `&mut self`.
unsafe impl Send for CoreHandle {}
unsafe impl Sync for CoreHandle {}

impl Drop for CoreHandle {
    fn drop(&mut self) {
        // SAFETY: the last owner of the core; the machine is still alive.
        unsafe { ffi::sd_core_destroy(self.core.as_ptr()) }
    }
}

/// Why a run returned, and the address of the instruction it concerns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stop {
    pub reason: Reason,
    pub pc: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The instruction budget ran out; pc is the next instruction.
    Limit,
    /// An SVC at pc with this number; the core's PC is past it.
    Svc(u32),
    /// A bad access by the instruction at pc, which the core's PC stays at.
    Fault {
        address: u64,
        access: Access,
        kind: FaultKind,
    },
    /// An instruction at pc that dynarmic does not decode, or decodes but can't run.
    Undefined,
    /// A BRK at pc with this immediate.
    Break(u32),
    /// Another exception that dynarmic raised, with its number.
    Exception(u32),
    /// [`Halter::halt`] was called from another thread.
    Halted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Fetch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    Unmapped,
    Protected,
}

/// All of a core's registers, as [`Core::save_context`] returns them (sd_context).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Context {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub v: [[u64; 2]; 32],
    pub pstate: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub reserved: u32,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
}

const _: () = assert!(std::mem::size_of::<Context>() == 31 * 8 + 16 + 32 * 16 + 16 + 16);

/// One AArch64 CPU of a machine.
pub struct Core {
    handle: Arc<CoreHandle>,
    processor_id: u32,
    count_ticks: bool,
    ticks: u64,
}

/// Makes a run of its core return [`Reason::Halted`], from another thread. It works on a core
/// made without `count_ticks`.
#[derive(Clone)]
pub struct Halter(Arc<CoreHandle>);

impl Halter {
    pub fn halt(&self) {
        // SAFETY: sd_halt is safe to call from another thread while the core runs.
        unsafe { ffi::sd_halt(self.0.core.as_ptr()) }
    }
}

macro_rules! registers {
    ($($(#[$doc:meta])* $name:ident, $set:ident, $type:ty, $get_fn:ident, $set_fn:ident;)*) => {
        $(
            $(#[$doc])*
            pub fn $name(&self) -> $type {
                // SAFETY: the core is alive.
                unsafe { ffi::$get_fn(self.raw()) }
            }

            pub fn $set(&mut self, value: $type) {
                // SAFETY: the core is alive, and doesn't run while self is borrowed mutably.
                unsafe { ffi::$set_fn(self.raw(), value) }
            }
        )*
    };
}

impl Core {
    fn raw(&self) -> *mut ffi::sd_core {
        self.handle.core.as_ptr()
    }

    pub fn processor_id(&self) -> u32 {
        self.processor_id
    }

    pub fn counts_ticks(&self) -> bool {
        self.count_ticks
    }

    /// The instructions the last run executed.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Register Xn; X31 reads as 0.
    pub fn x(&self, index: u32) -> u64 {
        // SAFETY: the core is alive; the C library checks the index.
        unsafe { ffi::sd_get_x(self.raw(), index) }
    }

    /// Set register Xn; a write to X31 is ignored.
    pub fn set_x(&mut self, index: u32, value: u64) {
        // SAFETY: as for x.
        unsafe { ffi::sd_set_x(self.raw(), index, value) }
    }

    registers! {
        sp, set_sp, u64, sd_get_sp, sd_set_sp;
        pc, set_pc, u64, sd_get_pc, sd_set_pc;
        pstate, set_pstate, u32, sd_get_pstate, sd_set_pstate;
        fpcr, set_fpcr, u32, sd_get_fpcr, sd_set_fpcr;
        fpsr, set_fpsr, u32, sd_get_fpsr, sd_set_fpsr;
        tpidr_el0, set_tpidr_el0, u64, sd_get_tpidr_el0, sd_set_tpidr_el0;
        tpidrro_el0, set_tpidrro_el0, u64, sd_get_tpidrro_el0, sd_set_tpidrro_el0;
        /// The system counter (CNTPCT_EL0). Each read of it by guest code returns it and then
        /// adds 1 to it.
        counter, set_counter, u64, sd_get_counter, sd_set_counter;
    }

    /// Vector register Vn as a 128-bit integer.
    pub fn v(&self, index: u32) -> u128 {
        let mut out = [0u64; 2];
        // SAFETY: out holds the two words sd_get_v writes.
        unsafe { ffi::sd_get_v(self.raw(), index, out.as_mut_ptr()) };
        u128::from(out[0]) | u128::from(out[1]) << 64
    }

    pub fn set_v(&mut self, index: u32, value: u128) {
        let words = [value as u64, (value >> 64) as u64];
        // SAFETY: words holds the two words sd_set_v reads.
        unsafe { ffi::sd_set_v(self.raw(), index, words.as_ptr()) }
    }

    pub fn save_context(&self) -> Context {
        let mut context = Context::default();
        // SAFETY: context has sd_context's layout.
        unsafe { ffi::sd_save_context(self.raw(), &mut context) };
        context
    }

    /// Load all registers; this also clears the core's exclusive reservation.
    pub fn restore_context(&mut self, context: &Context) {
        // SAFETY: context has sd_context's layout.
        unsafe { ffi::sd_restore_context(self.raw(), context) }
    }

    /// Run from the current PC until the code needs siicl, or for about `limit` instructions on a
    /// core that counts them.
    ///
    /// # Panics
    ///
    /// If the core belongs to another machine.
    pub fn run(&mut self, machine: &Machine, limit: Option<u64>) -> Result<Stop, Error> {
        assert!(
            Arc::ptr_eq(&self.handle._machine, &machine.handle),
            "core {} belongs to another machine",
            self.processor_id
        );
        let ticks = match limit {
            Some(0) => return Err(Error::ZeroLimit),
            Some(_) if !self.count_ticks => return Err(Error::Uncounted),
            Some(limit) => limit,
            None => UNLIMITED,
        };
        let mut out = ffi::sd_stop::default();
        // SAFETY: the core and its machine are alive, and the machine's pages can't change while
        // it is borrowed; out is an sd_stop.
        unsafe { ffi::sd_run(self.raw(), ticks, &mut out) };
        self.ticks = out.ticks;
        let reason = match out.reason {
            SD_LIMIT => Reason::Limit,
            SD_SVC => Reason::Svc(out.number),
            SD_FAULT => Reason::Fault {
                address: out.address,
                access: match out.access {
                    0 => Access::Read,
                    1 => Access::Write,
                    2 => Access::Fetch,
                    other => panic!("the C library reported a fault with access {other}"),
                },
                kind: match out.kind {
                    0 => FaultKind::Unmapped,
                    1 => FaultKind::Protected,
                    other => panic!("the C library reported a fault of kind {other}"),
                },
            },
            // An interpreter fallback means that dynarmic can't run the instruction.
            SD_UNDEFINED | SD_FALLBACK => Reason::Undefined,
            SD_BREAK => Reason::Break(out.number),
            SD_HALTED => Reason::Halted,
            // SD_EXCEPTION, and any reason this crate doesn't know.
            _ => Reason::Exception(out.number),
        };
        Ok(Stop { reason, pc: out.pc })
    }

    /// A handle that stops this core's runs from another thread.
    pub fn halter(&self) -> Halter {
        Halter(Arc::clone(&self.handle))
    }

    /// Translate the code in the range again on this core.
    pub fn invalidate(&mut self, address: u64, size: u64) {
        // SAFETY: the core is alive and doesn't run while self is borrowed mutably.
        unsafe { ffi::sd_invalidate(self.raw(), address, size) }
    }
}
