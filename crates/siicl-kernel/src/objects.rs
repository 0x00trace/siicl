//! The kernel objects a process holds handles to, and the handle table that names them.
//!
//! The kernel keeps each kind of object in a list of its own, and an object is named by its index
//! there (an id), so objects refer to each other without shared ownership. A port of the objects
//! in the reference's \`siicl.kernel\`.

use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;

use siicl_cpu::{Context, READ, WRITE};

use crate::addrspace::{AddressSpace, AddressSpaceError, Memory, Update};

/// A thread: its index in the kernel's threads, which is also its number in logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadId(pub usize);

/// An event, whose two sides (the one that signals and the one threads wait for) share an id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferId(pub usize);

/// What a handle names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    /// The process itself, which only the pseudo-handle for the current process names.
    Process,
    Thread(ThreadId),
    /// The side of an event that signals it.
    Event(EventId),
    /// The side of an event that threads wait for.
    Readable(EventId),
    Shared(SharedId),
    Transfer(TransferId),
}

/// What the kernel refuses, with the reference's message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessError(pub String);

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProcessError {}

/// Handles as the kernel makes them: a slot index in the low 15 bits and a serial number above it.
///
/// A new handle takes the lowest free slot, and the next serial number, which counts from 1 to
/// 0x7FFF and starts again at 1, for the whole table.
#[derive(Clone, Debug)]
pub struct HandleTable {
    slots: Vec<Option<(u32, Object)>>,
    /// The slots in use, in the order their handles were made, as the reference's dict keeps them.
    order: Vec<usize>,
    serial: u32,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self::new(1024)
    }
}

impl HandleTable {
    pub fn new(size: usize) -> HandleTable {
        HandleTable {
            slots: vec![None; size],
            order: Vec::new(),
            serial: 0,
        }
    }

    pub fn add(&mut self, obj: Object) -> Result<u32, ProcessError> {
        let index = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| ProcessError("the handle table is full".into()))?;
        self.serial = self.serial % 0x7FFF + 1;
        self.slots[index] = Some((self.serial, obj));
        self.order.push(index);
        Ok((self.serial << 15) | index as u32)
    }

    pub fn get(&self, handle: u32) -> Option<Object> {
        match self.slots.get((handle & 0x7FFF) as usize)? {
            Some((serial, obj)) if *serial == handle >> 15 => Some(*obj),
            _ => None,
        }
    }

    /// Close a handle; false when there is no such handle.
    pub fn close(&mut self, handle: u32) -> bool {
        if self.get(handle).is_none() {
            return false;
        }
        let index = (handle & 0x7FFF) as usize;
        self.slots[index] = None;
        self.order.retain(|&i| i != index);
        true
    }

    /// The objects the handles name, in the order the handles were made.
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        self.order
            .iter()
            .map(|&i| self.slots[i].expect("a slot in order is in use").1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadState {
    Created,
    Runnable,
    Waiting,
    Exited,
}

impl ThreadState {
    pub fn name(self) -> &'static str {
        match self {
            ThreadState::Created => "created",
            ThreadState::Runnable => "runnable",
            ThreadState::Waiting => "waiting",
            ThreadState::Exited => "exited",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Thread {
    pub id: u64,
    pub number: usize,
    pub handle: u32,
    pub entry: u64,
    pub arg: u64,
    pub stack_top: u64,
    pub priority: u32,
    pub core: u32,
    pub affinity: u64,
    pub tls: u64,
    pub state: ThreadState,
    /// The registers saved when the thread last stopped; none before it first runs.
    pub context: Option<Context>,
    pub pc: u64,
    /// Registers to set before the thread runs again.
    pub pending: BTreeMap<u32, u64>,
    pub wait_kind: Option<&'static str>,
    /// When a wait ends, in ticks.
    pub deadline: Option<u64>,
    /// The threads that wait for this one to exit.
    pub sync_waiters: Vec<ThreadId>,
}

impl Thread {
    pub fn is_signaled(&self) -> bool {
        self.state == ThreadState::Exited
    }

    pub fn describe(&self) -> String {
        let wait = match (self.state, self.wait_kind) {
            (ThreadState::Waiting, Some(kind)) => format!(", waiting ({kind})"),
            (ThreadState::Waiting, None) => ", waiting (None)".to_string(),
            _ => String::new(),
        };
        format!(
            "thread {} (id {:#x}, handle {:#x}, priority {}, core {}): {}{wait}",
            self.number,
            self.id,
            self.handle,
            self.priority,
            self.core,
            self.state.name()
        )
    }
}

/// An event, as a service hands one out: it signals its readable side, which threads wait for.
#[derive(Clone, Debug)]
pub struct Event {
    pub name: String,
    pub signaled: bool,
    /// The threads that wait for the readable side.
    pub sync_waiters: Vec<ThreadId>,
}

impl Event {
    pub fn new(name: &str) -> Event {
        Event {
            name: name.to_string(),
            signaled: false,
            sync_waiters: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.signaled = false;
    }
}

/// Memory a service shares with the game, which maps it with MapSharedMemory.
#[derive(Clone, Debug)]
pub struct SharedMemory {
    pub name: String,
    /// None until the first MapSharedMemory decides it, for memory whose size the game knows best.
    pub size: Option<u64>,
    pub memory: Option<Rc<Memory>>,
}

impl SharedMemory {
    pub fn new(name: &str, size: Option<u64>) -> Result<SharedMemory, AddressSpaceError> {
        let mut shared = SharedMemory {
            name: name.to_string(),
            size: None,
            memory: None,
        };
        if let Some(size) = size {
            shared.allocate(size)?;
        }
        Ok(shared)
    }

    pub fn allocate(&mut self, size: u64) -> Result<(), AddressSpaceError> {
        self.memory = Some(Memory::new(size)?);
        self.size = Some(size);
        Ok(())
    }
}

/// Memory the game lends to a service. Its pages stay locked to the permission the game keeps
/// (often none) until the handle is closed.
#[derive(Clone, Debug)]
pub struct TransferMemory {
    pub address: u64,
    pub size: u64,
    pub perm: u32,
    /// A service holds it, so closing the game's handle does not give the pages back.
    pub kept: bool,
    /// The game has closed its handle.
    pub closed: bool,
}

impl TransferMemory {
    pub fn new(address: u64, size: u64, perm: u32) -> TransferMemory {
        TransferMemory {
            address,
            size,
            perm,
            kept: false,
            closed: false,
        }
    }

    /// The service that held the memory let it go: the pages come back if the game's handle is
    /// closed.
    pub fn release(&mut self, space: &mut AddressSpace) -> Result<(), AddressSpaceError> {
        self.kept = false;
        if self.closed {
            let change = Update {
                perm: Some(READ | WRITE),
                attribute: Some(0),
                ..Update::default()
            };
            space.update(self.address, self.size, change)?;
        }
        Ok(())
    }
}
