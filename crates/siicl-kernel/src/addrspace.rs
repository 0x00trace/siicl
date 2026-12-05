//! The guest address space: where things are mapped, with what permissions and in which state.
//!
//! The layout follows the system's 39-bit address space, the type games use, with fixed addresses
//! instead of random ones, so every run places everything at the same address. The kernel reports
//! these regions to the game through GetInfo, so the game finds them itself.
//!
//! Every mapping is backed by host memory that siicl allocates ([\`Memory\`]). The CPU maps the guest
//! pages straight onto it, so two guest ranges can share the same memory, as MapMemory and shared
//! memory need. A port of the reference's \`siicl.addrspace\`.

use std::fmt;
use std::ptr::NonNull;
use std::rc::Rc;

use siicl_cpu::{EXECUTE, HostMemory, Machine, PAGE, READ, WRITE};

pub const GIB: u64 = 1 << 30;

/// The guest address space's bits: a game's process has a 39-bit address space.
pub const ADDRESS_BITS: u32 = 39;

/// What a range of guest memory holds, as QueryMemory reports it (svc::MemoryState).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MemoryState {
    Free = 0x00,
    Io = 0x01,
    Static = 0x02,
    Code = 0x03,
    CodeData = 0x04,
    Normal = 0x05,
    Shared = 0x06,
    Alias = 0x07,
    AliasCode = 0x08,
    AliasCodeData = 0x09,
    Ipc = 0x0A,
    Stack = 0x0B,
    ThreadLocal = 0x0C,
    Transferred = 0x0D,
    SharedTransferred = 0x0E,
    SharedCode = 0x0F,
    Inaccessible = 0x10,
}

impl MemoryState {
    /// The state's name in logs: the reference's enum name in lowercase.
    pub fn name(self) -> &'static str {
        match self {
            MemoryState::Free => "free",
            MemoryState::Io => "io",
            MemoryState::Static => "static",
            MemoryState::Code => "code",
            MemoryState::CodeData => "code_data",
            MemoryState::Normal => "normal",
            MemoryState::Shared => "shared",
            MemoryState::Alias => "alias",
            MemoryState::AliasCode => "alias_code",
            MemoryState::AliasCodeData => "alias_code_data",
            MemoryState::Ipc => "ipc",
            MemoryState::Stack => "stack",
            MemoryState::ThreadLocal => "thread_local",
            MemoryState::Transferred => "transferred",
            MemoryState::SharedTransferred => "shared_transferred",
            MemoryState::SharedCode => "shared_code",
            MemoryState::Inaccessible => "inaccessible",
        }
    }
}

/// The bits of a range's memory attribute (svc::MemoryAttribute).
pub mod attribute {
    pub const NONE: u32 = 0;
    pub const LOCKED: u32 = 0x01;
    pub const IPC_LOCKED: u32 = 0x02;
    pub const DEVICE_SHARED: u32 = 0x04;
    pub const UNCACHED: u32 = 0x08;
    pub const PERMISSION_LOCKED: u32 = 0x10;
}

/// The end of a range, which can be 2**64 or past it for ranges the game names.
fn end_of(start: u64, size: u64) -> u128 {
    u128::from(start) + u128::from(size)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    pub size: u64,
}

impl Range {
    pub const fn new(start: u64, size: u64) -> Range {
        Range { start, size }
    }

    /// The first address past the range. The ranges of a layout end below 2**64.
    pub fn end(&self) -> u64 {
        self.start + self.size
    }

    /// Whether the range holds all of size bytes at address.
    pub fn contains(&self, address: u64, size: u64) -> bool {
        self.start <= address && end_of(address, size) <= end_of(self.start, self.size)
    }
}

/// Where each region of the address space is.
///
/// space: every address the process may map. code: where the loader places the modules. alias,
/// heap and stack: the regions of those names that GetInfo reports. kernel_map: where the kernel
/// maps its own things for the process, such as thread-local storage. remote: the Switch 2's
/// remote region, which GetInfo also reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub space: Range,
    pub code: Range,
    pub alias: Range,
    pub heap: Range,
    pub stack: Range,
    pub kernel_map: Range,
    pub remote: Range,
}

pub const LAYOUT_39BIT: Layout = Layout {
    space: Range::new(0x0800_0000, (1 << 39) - 0x0800_0000),
    code: Range::new(0x0800_0000, 16 * GIB - 0x0800_0000),
    alias: Range::new(64 * GIB, 64 * GIB),
    heap: Range::new(128 * GIB, 32 * GIB),
    stack: Range::new(192 * GIB, 2 * GIB),
    kernel_map: Range::new(256 * GIB, 64 * GIB),
    remote: Range::new(384 * GIB, 32 * GIB),
};

/// Zeroed host memory that backs guest pages, which ranges of guest addresses share through an
/// \`Rc\`. The host commits its pages when they are first touched.
///
/// The guest's code reads and writes it inside [\`siicl_cpu::Core::run\`], and the kernel only
/// between runs, on the same thread: a \`Memory\` can't leave that thread, and its bytes are only
/// copied in and out, never lent as a slice.
pub struct Memory {
    _host: HostMemory,
    ptr: NonNull<u8>,
    len: u64,
}

impl Memory {
    pub fn new(size: u64) -> Result<Rc<Memory>> {
        let mut host = HostMemory::new(size).map_err(|err| AddressSpaceError(err.to_string()))?;
        let ptr = NonNull::new(host.as_mut_ptr()).expect("a mapping is never at address 0");
        Ok(Rc::new(Memory {
            _host: host,
            ptr,
            len: size,
        }))
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Where the memory is on the host.
    pub fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn holds(&self, offset: u64, len: usize) -> bool {
        end_of(offset, len as u64) <= u128::from(self.len)
    }

    /// Copy out \`out.len()\` bytes from offset; false when they run past the end.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> bool {
        if !self.holds(offset, out.len()) {
            return false;
        }
        // SAFETY: the bytes are inside the mapping, which lives as long as self. Guest code
        // doesn't run while the kernel's thread is here (see the type's documentation).
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.as_ptr().add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        true
    }

    /// Copy in data at offset; false, and nothing written, when it runs past the end.
    pub fn write(&self, offset: u64, data: &[u8]) -> bool {
        if !self.holds(offset, data.len()) {
            return false;
        }
        // SAFETY: as for read. No slice of the memory is ever lent, so nothing borrows the bytes.
        unsafe {
            std::ptr::copy(
                data.as_ptr(),
                self.ptr.as_ptr().add(offset as usize),
                data.len(),
            );
        }
        true
    }
}

impl fmt::Debug for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Memory({:#x} bytes at {:#x})", self.len, self.address())
    }
}

/// A mapped range, or what QueryMemory reports for a range. name says what it is in logs, such as
/// "main .text".
#[derive(Clone, Debug)]
pub struct Block {
    pub start: u64,
    pub size: u64,
    pub perm: u32,
    pub state: MemoryState,
    pub name: String,
    pub attribute: u32,
    /// The host memory behind a mapped block; none for free or inaccessible memory.
    pub memory: Option<Rc<Memory>>,
    /// Where the block starts in memory. For a block that QueryMemory merged from neighbours, it is
    /// counted from the block that holds the address asked about, and can wrap below 0 as in the
    /// reference, where it goes negative.
    pub offset: u64,
}

/// Blocks are equal when everything but their memory is, as in the reference.
impl PartialEq for Block {
    fn eq(&self, other: &Self) -> bool {
        (
            self.start,
            self.size,
            self.perm,
            self.state,
            &self.name,
            self.attribute,
            self.offset,
        ) == (
            other.start,
            other.size,
            other.perm,
            other.state,
            &other.name,
            other.attribute,
            other.offset,
        )
    }
}

impl Block {
    fn new(start: u64, size: u64, perm: u32, state: MemoryState) -> Block {
        Block {
            start,
            size,
            perm,
            state,
            name: String::new(),
            attribute: 0,
            memory: None,
            offset: 0,
        }
    }

    /// The first address past the block. The inaccessible block past the address space ends at
    /// 2**64, which wraps to 0 here.
    pub fn end(&self) -> u64 {
        self.start.wrapping_add(self.size)
    }

    /// Where the block starts on the host, with the offset's wrapping (0 for a block without memory).
    pub fn host_address(&self) -> u64 {
        self.memory
            .as_ref()
            .map_or(0, |m| m.address())
            .wrapping_add(self.offset)
    }
}

/// A range the address space refuses, with the reference's message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressSpaceError(pub String);

impl fmt::Display for AddressSpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AddressSpaceError {}

impl From<siicl_cpu::Error> for AddressSpaceError {
    fn from(err: siicl_cpu::Error) -> Self {
        AddressSpaceError(err.to_string())
    }
}

type Result<T> = std::result::Result<T, AddressSpaceError>;

/// What [\`AddressSpace::update\`] changes; None leaves a field as it is.
#[derive(Clone, Debug, Default)]
pub struct Update {
    pub perm: Option<u32>,
    pub state: Option<MemoryState>,
    pub attribute: Option<u32>,
    pub name: Option<String>,
}

/// The process's address space: the CPU's page tables (a [\`Machine\`]) and the blocks mapped in them.
pub struct AddressSpace {
    machine: Machine,
    pub layout: Layout,
    blocks: Vec<Block>, // sorted by start, never overlapping
}

fn check_pages(start: u64, size: u64) -> Result<()> {
    if !start.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
        return Err(AddressSpaceError(format!(
            "{start:#x}+{size:#x} is not a whole number of pages"
        )));
    }
    Ok(())
}

fn page_up(n: u64) -> u64 {
    n.div_ceil(PAGE) * PAGE
}

impl AddressSpace {
    /// An empty address space on a machine with one core.
    pub fn new(layout: Layout) -> Result<AddressSpace> {
        Ok(Self::with_machine(Machine::new(1, ADDRESS_BITS)?, layout))
    }

    /// An address space on a machine that has nothing mapped.
    pub fn with_machine(machine: Machine, layout: Layout) -> AddressSpace {
        AddressSpace {
            machine,
            layout,
            blocks: Vec::new(),
        }
    }

    /// The machine, which a core runs on. Its pages change only through the address space.
    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    /// The machine, to make cores on it.
    pub fn machine_mut(&mut self) -> &mut Machine {
        &mut self.machine
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn mapped_size(&self) -> u64 {
        self.blocks.iter().map(|b| b.size).sum()
    }

    /// Map size bytes at start on new zeroed memory.
    pub fn map(
        &mut self,
        start: u64,
        size: u64,
        perm: u32,
        state: MemoryState,
        name: &str,
    ) -> Result<Block> {
        self.map_with(start, size, perm, state, name, None)
    }

    /// Map size bytes at start on memory that other ranges may map too, from the offset in it.
    pub fn map_memory(
        &mut self,
        start: u64,
        size: u64,
        perm: u32,
        state: MemoryState,
        name: &str,
        on: (Rc<Memory>, u64),
    ) -> Result<Block> {
        self.map_with(start, size, perm, state, name, Some(on))
    }

    fn map_with(
        &mut self,
        start: u64,
        size: u64,
        perm: u32,
        state: MemoryState,
        name: &str,
        memory: Option<(Rc<Memory>, u64)>,
    ) -> Result<Block> {
        check_pages(start, size)?;
        if !self.layout.space.contains(start, size) {
            return Err(AddressSpaceError(format!(
                "{start:#x}+{size:#x} is outside the address space"
            )));
        }
        if !self.is_free(start, size) {
            return Err(AddressSpaceError(format!(
                "{start:#x}+{size:#x} overlaps memory that is already mapped"
            )));
        }
        let (memory, offset) = match memory {
            Some(pair) => pair,
            None => (Memory::new(size)?, 0),
        };
        // The reference doesn't check this, and no caller of it maps past the end of the memory;
        // here it would let the guest reach host memory that isn't the block's.
        if end_of(offset, size) > u128::from(memory.len()) {
            return Err(AddressSpaceError(format!(
                "{start:#x}+{size:#x} runs past the end of its memory ({offset:#x} of {:#x} bytes)",
                memory.len()
            )));
        }
        let block = Block {
            name: name.to_string(),
            memory: Some(memory),
            offset,
            ..Block::new(start, size, perm, state)
        };
        // SAFETY: the bytes are inside the memory, which the block keeps alive while it is mapped;
        // unmap and update keep a block's memory in every block made from it, and the address space
        // unmaps nothing without dropping the block after it.
        unsafe {
            self.machine
                .map_host(start, size, perm, (block.host_address()) as *mut u8)?
        };
        let i = self.blocks.partition_point(|b| b.start <= start);
        self.blocks.insert(i, block.clone());
        Ok(block)
    }

    /// Unmap a range that is mapped all the way through, and return the blocks it held.
    pub fn unmap(&mut self, start: u64, size: u64) -> Result<Vec<Block>> {
        let blocks = self.range(start, size)?;
        for b in &blocks {
            self.machine.unmap(b.start, b.size)?;
            self.blocks.retain(|x| x.start != b.start);
        }
        Ok(blocks)
    }

    /// Change the permissions, state, attribute or name of a range that is mapped all the way
    /// through.
    pub fn update(&mut self, start: u64, size: u64, change: Update) -> Result<()> {
        for b in self.range(start, size)? {
            let new = Block {
                perm: change.perm.unwrap_or(b.perm),
                state: change.state.unwrap_or(b.state),
                attribute: change.attribute.unwrap_or(b.attribute),
                name: change.name.clone().unwrap_or_else(|| b.name.clone()),
                ..b.clone()
            };
            if new.perm != b.perm {
                self.machine.protect(b.start, b.size, new.perm)?;
            }
            let i = self.index_of(b.start);
            self.blocks[i] = new;
        }
        Ok(())
    }

    fn index_of(&self, start: u64) -> usize {
        self.blocks
            .binary_search_by_key(&start, |b| b.start)
            .expect("range() returned a block of the address space")
    }

    /// The blocks that cover start..start+size, split at its ends. An error if part of it is
    /// unmapped; the blocks are split all the same.
    pub fn range(&mut self, start: u64, size: u64) -> Result<Vec<Block>> {
        check_pages(start, size)?;
        let end = end_of(start, size);
        self.split(u128::from(start));
        self.split(end);
        let blocks: Vec<Block> = self
            .blocks
            .iter()
            .filter(|b| start <= b.start && end_of(b.start, b.size) <= end)
            .cloned()
            .collect();
        let mut covered = u128::from(start);
        for b in &blocks {
            if u128::from(b.start) != covered {
                break;
            }
            covered = end_of(b.start, b.size);
        }
        if covered != end {
            return Err(AddressSpaceError(format!(
                "{start:#x}+{size:#x} is not mapped all the way through"
            )));
        }
        Ok(blocks)
    }

    pub fn is_free(&self, start: u64, size: u64) -> bool {
        let i = self.blocks.partition_point(|b| b.start < start);
        if i > 0 && end_of(self.blocks[i - 1].start, self.blocks[i - 1].size) > u128::from(start) {
            return false;
        }
        !(i < self.blocks.len() && u128::from(self.blocks[i].start) < end_of(start, size))
    }

    /// The unmapped parts of start..start+size.
    pub fn free_ranges(&self, start: u64, size: u64) -> Vec<Range> {
        let mut out = Vec::new();
        let mut address = u128::from(start);
        let end = end_of(start, size);
        for b in &self.blocks {
            let (b_start, b_end) = (u128::from(b.start), end_of(b.start, b.size));
            if b_end <= address || b_start >= end {
                continue;
            }
            if b_start > address {
                out.push(Range::new(address as u64, (b_start - address) as u64));
            }
            address = address.max(b_end);
        }
        if address < end {
            // A range the game names can end past 2**64, beyond any block: its size still fits.
            out.push(Range::new(address as u64, (end - address) as u64));
        }
        out
    }

    /// The lowest page-aligned address in region with size free bytes.
    pub fn find_free(&self, region: Range, size: u64) -> Result<u64> {
        let mut address = region.start;
        for b in &self.blocks {
            if b.end() <= address {
                continue;
            }
            if u128::from(b.start) >= end_of(address, size) {
                break;
            }
            address = page_up(b.end());
        }
        if !region.contains(address, size) {
            return Err(AddressSpaceError(format!(
                "no {size:#x} bytes free in {:#x}+{:#x}",
                region.start, region.size
            )));
        }
        Ok(address)
    }

    pub fn map_free(
        &mut self,
        region: Range,
        size: u64,
        perm: u32,
        state: MemoryState,
        name: &str,
    ) -> Result<Block> {
        let start = self.find_free(region, size)?;
        self.map(start, size, perm, state, name)
    }

    /// What QueryMemory reports for address: the block that holds it, merged with neighbours that
    /// have the same state, permissions and attribute; for unmapped memory, the free gap around it.
    /// Past the end of the address space, everything is inaccessible.
    pub fn query(&self, address: u64) -> Block {
        let space_end = self.layout.space.end();
        if address >= space_end {
            return Block::new(
                space_end,
                0u64.wrapping_sub(space_end),
                0,
                MemoryState::Inaccessible,
            );
        }
        let i = self.blocks.partition_point(|b| b.start <= address);
        if i == 0 || address >= self.blocks[i - 1].end() {
            let start = if i > 0 { self.blocks[i - 1].end() } else { 0 };
            let end = self.blocks.get(i).map_or(space_end, |b| b.start);
            return Block::new(start, end - start, 0, MemoryState::Free);
        }
        let i = i - 1;
        let same = |a: &Block, b: &Block| {
            a.end() == b.start && (a.perm, a.state, a.attribute) == (b.perm, b.state, b.attribute)
        };
        let (mut first, mut last) = (i, i);
        while first > 0 && same(&self.blocks[first - 1], &self.blocks[first]) {
            first -= 1;
        }
        while last + 1 < self.blocks.len() && same(&self.blocks[last], &self.blocks[last + 1]) {
            last += 1;
        }
        let b = &self.blocks[i];
        let (start, end) = (self.blocks[first].start, self.blocks[last].end());
        Block {
            start,
            size: end - start,
            offset: b.offset.wrapping_sub(b.start - start),
            ..b.clone()
        }
    }

    fn split(&mut self, address: u128) {
        let Ok(address) = u64::try_from(address) else {
            return; // past 2**64, where no block reaches
        };
        let i = self.blocks.partition_point(|b| b.start <= address);
        if i == 0 {
            return;
        }
        let b = &self.blocks[i - 1];
        if b.start < address && address < b.end() {
            let head = Block {
                size: address - b.start,
                ..b.clone()
            };
            let tail = Block {
                start: address,
                size: b.end() - address,
                offset: b.offset + (address - b.start),
                ..b.clone()
            };
            self.blocks.splice(i - 1..i, [head, tail]);
        }
    }

    // Guest memory, whatever its permissions.

    pub fn read(
        &self,
        address: u64,
        size: usize,
    ) -> std::result::Result<Vec<u8>, siicl_cpu::Error> {
        self.machine.read(address, size)
    }

    pub fn read_into(
        &self,
        address: u64,
        out: &mut [u8],
    ) -> std::result::Result<(), siicl_cpu::Error> {
        self.machine.read_into(address, out)
    }

    pub fn read_u32(&self, address: u64) -> std::result::Result<u32, siicl_cpu::Error> {
        self.machine.read_u32(address)
    }

    pub fn read_u64(&self, address: u64) -> std::result::Result<u64, siicl_cpu::Error> {
        self.machine.read_u64(address)
    }

    /// A write to a page that can be executed makes every core translate its code again.
    pub fn write(
        &mut self,
        address: u64,
        data: &[u8],
    ) -> std::result::Result<(), siicl_cpu::Error> {
        self.machine.write(address, data)
    }

    pub fn write_u32(
        &mut self,
        address: u64,
        value: u32,
    ) -> std::result::Result<(), siicl_cpu::Error> {
        self.machine.write(address, &value.to_le_bytes())
    }

    pub fn write_u64(
        &mut self,
        address: u64,
        value: u64,
    ) -> std::result::Result<(), siicl_cpu::Error> {
        self.machine.write(address, &value.to_le_bytes())
    }
}

/// A permission as the logs write it, such as "r-x".
pub fn perm_text(perm: u32) -> String {
    [('r', READ), ('w', WRITE), ('x', EXECUTE)]
        .iter()
        .map(|&(c, bit)| if perm & bit != 0 { c } else { '-' })
        .collect()
}
