//! The process siicl runs a game in, as the system sets it up when it launches a game: it loads
//! the modules, gives the main thread a stack and thread-local storage, and sets the registers the
//! main thread starts with. A port of the setup in the reference's \`siicl.kernel.Process\`; the
//! scheduler and the SVCs build on it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use siicl_cpu::{Context, Core, PAGE, READ, WRITE};
use siicl_dump::npdm::Npdm;

use crate::addrspace::{AddressSpace, AddressSpaceError, Layout, MemoryState};
use crate::loader::{self, LoaderError, Module};
use crate::objects::{
    Event, EventId, HandleTable, Object, ProcessError, SharedId, SharedMemory, Thread, ThreadId,
    ThreadState, TransferId, TransferMemory,
};

/// Each thread's thread-local region; a page holds eight.
pub const TLS_SIZE: u64 = 0x200;
/// Where the kernel leaves each thread its own handle, for the SDK's mutexes.
pub const TLS_THREAD_HANDLE: u64 = 0x110;
/// The NPDM's address space type for a 64-bit process with a 39-bit address space.
pub const ADDRESS_SPACE_39BIT: u8 = 3;
pub const DEFAULT_STACK_SIZE: u64 = 0x100000;
pub const DEFAULT_PRIORITY: u32 = 44;
pub const PROCESS_ID: u64 = 0x51;
pub const FIRST_THREAD_ID: u64 = 0x100;

pub const TICK_HZ: u64 = 19_200_000;

pub const CURRENT_THREAD: u32 = 0xFFFF8000;
pub const CURRENT_PROCESS: u32 = 0xFFFF8001;

/// Nanoseconds in ticks of the 19.2 MHz system counter.
pub fn ns_to_ticks(ns: u64) -> u64 {
    (u128::from(ns) * 12 / 625) as u64
}

/// Why a process could not be set up, with the reference's message.
#[derive(Debug)]
pub enum SetupError {
    Process(ProcessError),
    Loader(LoaderError),
    Space(AddressSpaceError),
    Cpu(siicl_cpu::Error),
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SetupError::Process(err) => err.fmt(f),
            SetupError::Loader(err) => err.fmt(f),
            SetupError::Space(err) => err.fmt(f),
            SetupError::Cpu(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for SetupError {}

impl From<ProcessError> for SetupError {
    fn from(err: ProcessError) -> Self {
        SetupError::Process(err)
    }
}

impl From<LoaderError> for SetupError {
    fn from(err: LoaderError) -> Self {
        SetupError::Loader(err)
    }
}

impl From<AddressSpaceError> for SetupError {
    fn from(err: AddressSpaceError) -> Self {
        SetupError::Space(err)
    }
}

impl From<siicl_cpu::Error> for SetupError {
    fn from(err: siicl_cpu::Error) -> Self {
        SetupError::Cpu(err)
    }
}

/// A process and the kernel that runs it: the CPU, the address space and every kernel object.
pub struct Kernel {
    // The core is dropped before the address space, whose memory its machine maps.
    pub core: Core,
    /// The registers of a core that has never run, which a new thread starts from.
    blank: Context,
    pub space: AddressSpace,
    pub npdm: Option<Npdm>,
    pub modules: Vec<Module>,
    pub handles: HandleTable,
    pub threads: Vec<Thread>,
    pub events: Vec<Event>,
    pub shared: Vec<SharedMemory>,
    pub transfers: Vec<TransferMemory>,
    tls_free: VecDeque<u64>,
    pub ticks: u64,
    pub heap_size: u64,
    pub cores: Vec<u32>,
    /// The highest and the lowest priority a thread may have (the lowest number is the highest).
    pub priorities: (u32, u32),
    /// The SVCs the NPDM allows, or None for all.
    pub allowed_svcs: Option<BTreeSet<u32>>,
    pub ideal_core: u32,
    /// Each core's runnable threads, in the order they became runnable.
    pub queues: BTreeMap<u32, Vec<ThreadId>>,
    /// The title's program ID, which save data are kept by.
    pub program_id: u64,
    pub current: Option<ThreadId>,
    pub main_thread: ThreadId,
    pub user_exception_context: u64,
}

impl Kernel {
    /// Set up a process for the modules, as the NPDM (if any) describes it, and make its main
    /// thread ready to run.
    pub fn new(
        modules: &BTreeMap<String, Vec<u8>>,
        npdm: Option<Npdm>,
        layout: Layout,
    ) -> Result<Kernel, SetupError> {
        if let Some(npdm) = &npdm
            && npdm.address_space_type() != ADDRESS_SPACE_39BIT
        {
            return Err(ProcessError(format!(
                "siicl runs only 64-bit processes with a 39-bit address space, not {}",
                npdm.address_space()
            ))
            .into());
        }
        let mut space = AddressSpace::new(layout)?;
        let core = space.machine_mut().core(true)?;
        let blank = core.save_context();
        let loaded = loader::load(&mut space, modules, None)?;
        let caps = npdm.as_ref().map(|n| &n.caps);
        let (cores, priorities) = match caps {
            Some(caps) if caps.min_core.is_some() => (
                (caps.min_core.unwrap()..=caps.max_core.unwrap_or(0)).collect(),
                (
                    caps.highest_priority.unwrap_or(0),
                    caps.lowest_priority.unwrap_or(0),
                ),
            ),
            _ => (vec![0, 1, 2, 3], (0, 63)),
        };
        let allowed_svcs = caps.filter(|c| !c.svcs.is_empty()).map(|c| c.svcs.clone());
        let ideal_core = npdm
            .as_ref()
            .map_or(cores.first().copied().unwrap_or(0), |n| {
                u32::from(n.main_thread_core)
            });
        let queues = cores.iter().map(|&c| (c, Vec::new())).collect();
        let stack_size = npdm
            .as_ref()
            .map_or(DEFAULT_STACK_SIZE, |n| u64::from(n.main_thread_stack_size));
        let priority = npdm
            .as_ref()
            .map_or(DEFAULT_PRIORITY, |n| u32::from(n.main_thread_priority));
        let program_id = npdm.as_ref().map_or(0, |n| n.program_id);
        let mut kernel = Kernel {
            core,
            blank,
            space,
            npdm,
            modules: loaded,
            handles: HandleTable::default(),
            threads: Vec::new(),
            events: Vec::new(),
            shared: Vec::new(),
            transfers: Vec::new(),
            tls_free: VecDeque::new(),
            ticks: 0,
            heap_size: 0,
            cores,
            priorities,
            allowed_svcs,
            ideal_core,
            queues,
            program_id,
            current: None,
            main_thread: ThreadId(0),
            user_exception_context: 0,
        };
        let stack = kernel.space.map_free(
            layout.stack,
            stack_size.div_ceil(PAGE) * PAGE,
            READ | WRITE,
            MemoryState::Stack,
            "main thread stack",
        )?;
        let entry = kernel.modules[0].base;
        let main = kernel.new_thread(entry, 0, stack.end(), priority, ideal_core)?;
        kernel.main_thread = main;
        let handle = kernel.threads[main.0].handle;
        kernel.threads[main.0].pending.insert(1, u64::from(handle));
        kernel.start_thread(main)?;
        kernel.switch_to(main);
        Ok(kernel)
    }

    /// A new thread, in the created state, with thread-local storage and a handle.
    pub fn new_thread(
        &mut self,
        entry: u64,
        arg: u64,
        stack_top: u64,
        priority: u32,
        core: u32,
    ) -> Result<ThreadId, SetupError> {
        let id = ThreadId(self.threads.len());
        let tls = self.new_tls()?;
        let handle = self.handles.add(Object::Thread(id))?;
        self.threads.push(Thread {
            id: FIRST_THREAD_ID + id.0 as u64,
            number: id.0,
            handle,
            entry,
            arg,
            stack_top,
            priority,
            core,
            affinity: 1u64.checked_shl(core).unwrap_or(0),
            tls,
            state: ThreadState::Created,
            context: None,
            pc: entry,
            pending: BTreeMap::new(),
            wait_kind: None,
            deadline: None,
            sync_waiters: Vec::new(),
        });
        self.space.write_u32(tls + TLS_THREAD_HANDLE, handle)?;
        Ok(id)
    }

    /// A thread-local region: the next free one of a page the kernel maps for eight of them.
    pub fn new_tls(&mut self) -> Result<u64, AddressSpaceError> {
        if self.tls_free.is_empty() {
            let page = self.space.map_free(
                self.space.layout.kernel_map,
                PAGE,
                READ | WRITE,
                MemoryState::ThreadLocal,
                "thread-local storage",
            )?;
            self.tls_free = (0..PAGE / TLS_SIZE)
                .map(|i| page.start + i * TLS_SIZE)
                .collect();
        }
        Ok(self
            .tls_free
            .pop_front()
            .expect("a page holds thread-local regions"))
    }

    pub fn add_event(&mut self, name: &str) -> EventId {
        self.events.push(Event::new(name));
        EventId(self.events.len() - 1)
    }

    pub fn add_shared(&mut self, shared: SharedMemory) -> SharedId {
        self.shared.push(shared);
        SharedId(self.shared.len() - 1)
    }

    pub fn add_transfer(&mut self, transfer: TransferMemory) -> TransferId {
        self.transfers.push(transfer);
        TransferId(self.transfers.len() - 1)
    }

    // Objects

    pub fn thread_for(&self, handle: u32) -> Option<ThreadId> {
        if handle == CURRENT_THREAD {
            return self.current;
        }
        match self.handles.get(handle)? {
            Object::Thread(id) => Some(id),
            _ => None,
        }
    }

    pub fn object_for(&self, handle: u32) -> Option<Object> {
        match handle {
            CURRENT_THREAD => self.current.map(Object::Thread),
            CURRENT_PROCESS => Some(Object::Process),
            _ => self.handles.get(handle),
        }
    }

    // Scheduling

    /// Make a created thread runnable on its core. An error for a core the process has no queue for,
    /// where the reference fails with a KeyError.
    pub fn start_thread(&mut self, id: ThreadId) -> Result<(), ProcessError> {
        let core = self.threads[id.0].core;
        let queue = self.queues.get_mut(&core).ok_or_else(|| {
            ProcessError(format!(
                "thread {} is on core {core}, which the process does not have",
                id.0
            ))
        })?;
        self.threads[id.0].state = ThreadState::Runnable;
        queue.push(id);
        Ok(())
    }

    /// Give the CPU to a thread: its saved registers, or those it starts with; then the registers it
    /// is owed.
    pub fn switch_to(&mut self, id: ThreadId) {
        if self.current != Some(id) {
            let thread = &self.threads[id.0];
            match &thread.context {
                None => {
                    self.core.restore_context(&self.blank);
                    self.core.set_pc(thread.entry);
                    self.core.set_sp(thread.stack_top);
                    self.core.set_x(0, thread.arg);
                    self.core.set_tpidrro_el0(thread.tls);
                }
                Some(context) => self.core.restore_context(context),
            }
            self.current = Some(id);
        }
        for (reg, value) in std::mem::take(&mut self.threads[id.0].pending) {
            self.core.set_x(reg, value);
        }
    }

    // Logs

    /// Guest time in seconds.
    pub fn seconds(&self) -> f64 {
        self.ticks as f64 / TICK_HZ as f64
    }

    pub fn module_at(&self, address: u64) -> Option<&Module> {
        self.modules.iter().find(|m| m.contains(address))
    }

    /// An address as a module and offset, such as "main+0x1a4", or as the block that holds it.
    pub fn describe_address(&self, address: u64) -> String {
        if let Some(module) = self.module_at(address) {
            return format!("{}+{:#x}", module.name, address - module.base);
        }
        let block = self.space.query(address);
        if block.state != MemoryState::Free && !block.name.is_empty() {
            return format!("{}+{:#x}", block.name, address - block.start);
        }
        format!("{address:#x}")
    }
}
