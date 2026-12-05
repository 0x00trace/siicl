//! A reader for the GPU's command stream: GPFIFO entries and the pushbuffers they point to.
//!
//! A channel's work is a list of GPFIFO entries, 8 bytes each. An entry names a run of 32-bit words in
//! GPU memory (a pushbuffer segment): the low 40 bits hold its address (word-aligned), bit 41 marks a
//! subroutine rather than the main buffer, bits 42-62 hold the length in words, and bit 63 asks the GPU
//! to finish this segment before it fetches the next.
//!
//! The words are method headers, each followed by the values it writes (the Fermi-and-later format of
//! NVIDIA's open GPU documentation, used unchanged since Maxwell). A header holds a method address in
//! bits 0-12 (in words; the byte address in NVIDIA's class headers is four times it), a subchannel in
//! bits 13-15, a count in bits 16-28 and an opcode in bits 29-31:
//!
//! - 1, increasing: count values to consecutive methods;
//! - 3, non-increasing: count values to the same method;
//! - 5, increase once: the first value to the method, the rest to the next one;
//! - 4, immediate: no values follow, and bits 16-28 are the value itself;
//! - 0 and 2 with bits 16-17 clear: the older increasing and non-increasing forms, with the method's
//!   byte address in bits 2-12 and the count in bits 18-28; 0 with bits 16-17 set changes the subdevice
//!   mask, and an all-zero word does nothing;
//! - 7 ends the segment.
//!
//! Each subchannel addresses one engine object. Methods below 0x100 (bytes) go to the channel itself
//! (the "host" class), whatever the subchannel; method 0, SET_OBJECT, binds the subchannel to the class
//! in the low 16 bits of its value, and later methods of that subchannel go to that class's engine.
//!
//! Methods are byte addresses here, as in NVIDIA's class headers. The decoder counts the writes of each
//! class and method in flat tables indexed by the method's word address, and calls a sink for each
//! write, so decoding allocates nothing. Classes it does not know get no table of their own: a
//! malformed stream can bind any number of them, so their writes are counted in a map instead.

use std::collections::HashMap;
use std::fmt;

use crate::memory::Memory;

/// Byte addresses below this go to the channel's host class.
pub const HOST_METHODS: u32 = 0x100;
pub const SET_OBJECT: u32 = 0x0;

pub const INCREASING_OLD: u32 = 0;
pub const INCREASING: u32 = 1;
pub const NON_INCREASING_OLD: u32 = 2;
pub const NON_INCREASING: u32 = 3;
pub const IMMEDIATE: u32 = 4;
pub const INCREASE_ONCE: u32 = 5;
pub const END_SEGMENT: u32 = 7;

pub const TWO_D: u16 = 0x902D;
pub const I2M: u16 = 0xA140;
pub const GPFIFO: u16 = 0xC76F;
pub const THREE_D: u16 = 0xC797;
pub const DMA: u16 = 0xC7B5;
pub const COMPUTE: u16 = 0xC7C0;

/// Short names of the classes the Switch 2's GPU reports.
pub fn class_short_name(number: u16) -> Option<&'static str> {
    Some(match number {
        TWO_D => "2D",
        I2M => "I2M",
        GPFIFO => "GPFIFO",
        THREE_D => "3D",
        DMA => "DMA",
        COMPUTE => "compute",
        _ => return None,
    })
}

/// Where a method write goes: the channel's host class, a subchannel no SET_OBJECT has bound yet, or
/// the class bound to the subchannel. The order (host, unbound, then classes by number) is the order
/// of the decoder's summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Target {
    Host,
    Unbound,
    Class(u16),
}

impl fmt::Display for Target {
    /// "host", "unbound", "3D 0xc797" or "class 0x1234".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Target::Host => f.write_str("host"),
            Target::Unbound => f.write_str("unbound"),
            Target::Class(n) => match class_short_name(n) {
                Some(name) => write!(f, "{name} {n:#06x}"),
                None => write!(f, "class {n:#06x}"),
            },
        }
    }
}

/// One GPFIFO entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    /// GPU address of the segment's first word.
    pub address: u64,
    /// Its length in 32-bit words.
    pub words: u32,
    /// Bit 41: not part of the main pushbuffer.
    pub subroutine: bool,
    /// Bit 63: the GPU finishes this segment before fetching the next.
    pub sync: bool,
}

impl Entry {
    pub fn unpack(raw: u64) -> Entry {
        Entry {
            address: raw & 0xFF_FFFF_FFFC,
            words: ((raw >> 42) & 0x1F_FFFF) as u32,
            subroutine: (raw >> 41) & 1 != 0,
            sync: raw >> 63 != 0,
        }
    }

    pub fn pack(&self) -> u64 {
        self.address
            | (self.subroutine as u64) << 41
            | (self.words as u64) << 42
            | (self.sync as u64) << 63
    }
}

/// The entries of little-endian raw data; a partial entry at the end is ignored.
pub fn parse_entries(data: &[u8]) -> Vec<Entry> {
    let (entries, _) = data.as_chunks::<8>();
    entries
        .iter()
        .map(|&raw| Entry::unpack(u64::from_le_bytes(raw)))
        .collect()
}

/// A method header in the current format: method is a byte address, count the number of values (or
/// the value itself for an immediate).
pub const fn header(opcode: u32, subchannel: u32, method: u32, count: u32) -> u32 {
    opcode << 29 | (count & 0x1FFF) << 16 | (subchannel & 7) << 13 | (method >> 2) & 0x1FFF
}

/// One value written to one method of a subchannel, with the class it went to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub subchannel: u8,
    /// Byte address.
    pub method: u32,
    pub value: u32,
    pub target: Target,
}

/// The number of word addresses a method can have: an increasing header can run past 0x7FFC.
const METHOD_WORDS: usize = 0x4000;

/// The writes counted for one target, by word address.
struct CountTable {
    target: Target,
    counts: Box<[u32]>,
}

/// Where the writes of a subchannel are counted: in a table, or among the sparse counts of the
/// classes without one.
#[derive(Clone, Copy)]
enum Counts {
    Table(usize),
    Sparse(u16),
}

/// Decodes a channel's pushbuffer words into method writes. It keeps its state between segments and
/// submits, as the GPU does: subchannel bindings and a method whose values are still to come.
pub struct Decoder {
    /// Subchannel -> class.
    bindings: [Option<u16>; 8],
    /// Subchannel -> where its writes are counted.
    subchannel_counts: [Counts; 8],
    /// Table 0 counts the host class and table 1 unbound subchannels; the others count the classes
    /// class_short_name() names, each made when a subchannel is first bound to it.
    tables: Vec<CountTable>,
    /// The (table, word address) of each count that is not zero, in no order.
    touched: Vec<(u16, u16)>,
    /// (class, word address) -> writes, for the classes without a table.
    sparse: HashMap<(u16, u16), u32>,
    pub errors: Vec<String>,
    // The method under way: its opcode, subchannel and method, values left and values seen.
    opcode: u32,
    subchannel: u8,
    method: u32,
    left: u32,
    seen: u32,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

const HOST_TABLE: usize = 0;
const UNBOUND_TABLE: usize = 1;

impl Decoder {
    pub fn new() -> Decoder {
        let table = |target| CountTable {
            target,
            counts: vec![0; METHOD_WORDS].into_boxed_slice(),
        };
        Decoder {
            bindings: [None; 8],
            subchannel_counts: [Counts::Table(UNBOUND_TABLE); 8],
            tables: vec![table(Target::Host), table(Target::Unbound)],
            touched: Vec::new(),
            sparse: HashMap::new(),
            errors: Vec::new(),
            opcode: 0,
            subchannel: 0,
            method: 0,
            left: 0,
            seen: 0,
        }
    }

    /// The class a subchannel is bound to.
    pub fn binding(&self, subchannel: u8) -> Option<u16> {
        self.bindings[subchannel as usize & 7]
    }

    /// The class a write goes to.
    #[inline]
    pub fn target(&self, subchannel: u8, method: u32) -> Target {
        if method < HOST_METHODS {
            return Target::Host;
        }
        match self.bindings[subchannel as usize & 7] {
            Some(class) => Target::Class(class),
            None => Target::Unbound,
        }
    }

    #[inline]
    fn emit(&mut self, subchannel: u8, method: u32, value: u32) -> Write {
        if method == SET_OBJECT {
            self.bind(subchannel, (value & 0xFFFF) as u16);
        }
        let counts = if method < HOST_METHODS {
            Counts::Table(HOST_TABLE)
        } else {
            self.subchannel_counts[subchannel as usize]
        };
        let index = (method >> 2) as usize & (METHOD_WORDS - 1);
        let target = match counts {
            Counts::Table(table) => {
                let count = &mut self.tables[table].counts[index];
                if *count == 0 {
                    self.touched.push((table as u16, index as u16));
                }
                *count = count.wrapping_add(1);
                self.tables[table].target
            }
            Counts::Sparse(class) => {
                let count = self.sparse.entry((class, index as u16)).or_insert(0);
                *count = count.wrapping_add(1);
                Target::Class(class)
            }
        };
        Write {
            subchannel,
            method,
            value,
            target,
        }
    }

    fn bind(&mut self, subchannel: u8, class: u16) {
        let target = Target::Class(class);
        let counts = if class_short_name(class).is_none() {
            Counts::Sparse(class)
        } else {
            Counts::Table(match self.tables.iter().position(|t| t.target == target) {
                Some(table) => table,
                None => {
                    self.tables.push(CountTable {
                        target,
                        counts: vec![0; METHOD_WORDS].into_boxed_slice(),
                    });
                    self.tables.len() - 1
                }
            })
        };
        self.bindings[subchannel as usize] = Some(class);
        self.subchannel_counts[subchannel as usize] = counts;
    }

    /// Decodes words, calling sink with each write in order. A method whose values run past the end
    /// of the words continues in the next call.
    pub fn decode(&mut self, words: &[u32], mut sink: impl FnMut(Write)) {
        let mut i = 0;
        while i < words.len() {
            if self.left > 0 {
                let take = (self.left as usize).min(words.len() - i);
                let (opcode, subchannel, method) = (self.opcode, self.subchannel, self.method);
                for (k, &word) in words[i..i + take].iter().enumerate() {
                    let seen = self.seen + k as u32;
                    let address = match opcode {
                        INCREASING | INCREASING_OLD => method + 4 * seen,
                        INCREASE_ONCE if seen > 0 => method + 4,
                        _ => method,
                    };
                    sink(self.emit(subchannel, address, word));
                }
                self.seen += take as u32;
                self.left -= take as u32;
                i += take;
                continue;
            }
            let word = words[i];
            i += 1;
            let opcode = word >> 29;
            let subchannel = ((word >> 13) & 7) as u8;
            match opcode {
                INCREASING | NON_INCREASING | INCREASE_ONCE => {
                    let count = (word >> 16) & 0x1FFF;
                    if count > 0 {
                        self.start(opcode, subchannel, (word & 0x1FFF) << 2, count);
                    }
                }
                IMMEDIATE => {
                    sink(self.emit(subchannel, (word & 0x1FFF) << 2, (word >> 16) & 0x1FFF))
                }
                INCREASING_OLD | NON_INCREASING_OLD => {
                    if word == 0 || (word >> 16) & 3 != 0 {
                        continue; // a no-op, or a subdevice mask operation
                    }
                    let count = (word >> 18) & 0x7FF;
                    if count > 0 {
                        self.start(opcode, subchannel, word & 0x1FFC, count);
                    }
                }
                END_SEGMENT => return,
                _ => {
                    self.errors
                        .push(format!("reserved opcode in word {word:#010x}"));
                    return;
                }
            }
        }
    }

    fn start(&mut self, opcode: u32, subchannel: u8, method: u32, count: u32) {
        (
            self.opcode,
            self.subchannel,
            self.method,
            self.left,
            self.seen,
        ) = (opcode, subchannel, method, count, 0);
    }

    /// The writes counted for a target and method.
    pub fn count(&self, target: Target, method: u32) -> u32 {
        let index = (method >> 2) as usize & (METHOD_WORDS - 1);
        if let Some(table) = self.tables.iter().find(|t| t.target == target) {
            return table.counts[index];
        }
        match target {
            Target::Class(class) => self.sparse.get(&(class, index as u16)).copied(),
            _ => None,
        }
        .unwrap_or(0)
    }

    /// The writes counted so far, sorted by target and method.
    pub fn counts(&self) -> Vec<(Target, u32, u32)> {
        let mut counts: Vec<_> = self
            .touched
            .iter()
            .map(|&(table, index)| {
                let table = &self.tables[table as usize];
                (
                    table.target,
                    (index as u32) << 2,
                    table.counts[index as usize],
                )
            })
            .chain(
                self.sparse
                    .iter()
                    .filter(|&(_, &n)| n != 0)
                    .map(|(&(class, index), &n)| (Target::Class(class), (index as u32) << 2, n)),
            )
            .collect();
        counts.sort_unstable();
        counts
    }

    /// Forgets the counts, and frees the memory of the sparse ones.
    pub fn clear_counts(&mut self) {
        for &(table, index) in &self.touched {
            self.tables[table as usize].counts[index as usize] = 0;
        }
        self.touched.clear();
        self.sparse = HashMap::new();
    }

    /// The writes counted so far, by class and method: "3D 0xc797: 0x200 x4, 0x204 x1; ...".
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        let mut last = None;
        for (target, method, n) in self.counts() {
            if last != Some(target) {
                if last.is_some() {
                    text.push_str("; ");
                }
                let _ = write!(text, "{target}: {method:#x} x{n}");
                last = Some(target);
            } else {
                let _ = write!(text, ", {method:#x} x{n}");
            }
        }
        text
    }
}

/// Reads an entry's words through GPU memory into words, replacing what it held; false when any of
/// them is not mapped.
pub fn read_segment(
    memory: &mut (impl Memory + ?Sized),
    entry: &Entry,
    words: &mut Vec<u32>,
) -> bool {
    words.clear();
    words.resize(entry.words as usize, 0);
    let bytes: &mut [u8] = words_as_bytes(words);
    if !memory.read(entry.address, bytes) {
        return false;
    }
    if cfg!(target_endian = "big") {
        for word in words.iter_mut() {
            *word = u32::from_le(*word);
        }
    }
    true
}

/// The bytes of a slice of words, to read into it in place.
fn words_as_bytes(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: u8 has no alignment and no invalid values, and the length covers the same bytes.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4) }
}

/// Bytes the GPU writes to memory when a semaphore is released: the payload, alone or with a timestamp.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Release {
    /// GPU address.
    pub address: u64,
    bytes: [u8; 16],
    len: u8,
    /// The class that released it.
    pub source: &'static str,
}

impl Release {
    pub fn new(address: u64, data: &[u8], source: &'static str) -> Release {
        let mut bytes = [0; 16];
        bytes[..data.len()].copy_from_slice(data);
        Release {
            address,
            bytes,
            len: data.len() as u8,
            source,
        }
    }

    /// The bytes to write.
    pub fn data(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

impl fmt::Debug for Release {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Release({:#x}, {:02x?}, {:?})",
            self.address,
            self.data(),
            self.source
        )
    }
}

impl fmt::Display for Release {
    /// "host 0x1020000004 <- 0x7", with " (16 bytes)" when it writes more than one word.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data();
        let mut first = [0; 4];
        let n = data.len().min(4);
        first[..n].copy_from_slice(&data[..n]);
        write!(
            f,
            "{} {:#x} <- {:#x}",
            self.source,
            self.address,
            u32::from_le_bytes(first)
        )?;
        if data.len() != 4 {
            write!(f, " ({} bytes)", data.len())?;
        }
        Ok(())
    }
}

// Semaphore methods, from NVIDIA's open class headers. The host class: SEMAPHOREA-D (the address's
// upper 8 bits, its lower 32 bits, the payload, the operation) and the newer SEM_ADDR_LO..SEM_EXECUTE.
pub const HOST_SEMAPHORE_A: u32 = 0x10;
pub const HOST_SEMAPHORE_B: u32 = 0x14;
pub const HOST_SEMAPHORE_C: u32 = 0x18;
pub const HOST_SEMAPHORE_D: u32 = 0x1C;
pub const HOST_SEM_ADDR_LO: u32 = 0x5C;
pub const HOST_SEM_ADDR_HI: u32 = 0x60;
pub const HOST_SEM_PAYLOAD_LO: u32 = 0x64;
pub const HOST_SEM_PAYLOAD_HI: u32 = 0x68;
pub const HOST_SEM_EXECUTE: u32 = 0x6C;
// The 3D class's report semaphore and the copy engine's semaphore, released by LAUNCH_DMA.
pub const REPORT_SEMAPHORE_A: u32 = 0x1B00;
pub const REPORT_SEMAPHORE_B: u32 = 0x1B04;
pub const REPORT_SEMAPHORE_C: u32 = 0x1B08;
pub const REPORT_SEMAPHORE_D: u32 = 0x1B0C;
pub const DMA_SEMAPHORE_A: u32 = 0x240;
pub const DMA_SEMAPHORE_B: u32 = 0x244;
pub const DMA_SEMAPHORE_PAYLOAD: u32 = 0x248;
pub const DMA_LAUNCH: u32 = 0x300;

/// A semaphore operation siicl does not perform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skipped {
    /// A host SEMAPHORED operation other than release and the acquires.
    HostOperation(u32),
    HostReduction,
    /// A 3D report of a counter siicl does not keep: it reads zero.
    Report3D(u32),
    /// A QMD's dependent action other than schedule and decrement.
    QmdDependentAction(u32),
    QmdReleaseReduction,
    /// A QMD release of a structure size siicl does not know.
    QmdReleaseStructure(u32),
}

impl fmt::Display for Skipped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Skipped::HostOperation(operation) => {
                write!(f, "host semaphore operation {operation:#x}")
            }
            Skipped::HostReduction => f.write_str("host semaphore reduction"),
            Skipped::Report3D(counter) => write!(f, "3D report {counter}"),
            Skipped::QmdDependentAction(action) => write!(f, "QMD dependent action {action}"),
            Skipped::QmdReleaseReduction => f.write_str("QMD release reduction"),
            Skipped::QmdReleaseStructure(size) => write!(f, "QMD release structure {size}"),
        }
    }
}

/// Follows a channel's method writes and returns the semaphore releases among them, so that siicl
/// can write the values the game waits for. Acquires return nothing: siicl's earlier work has always
/// finished. timestamp gives the GPU time in nanoseconds.
///
/// It keeps only the registers the releases read: the host's semaphore methods, and those of the 3D
/// class's report semaphore and the copy engine's semaphore.
pub struct Semaphores {
    pub timestamp: Box<dyn FnMut() -> u64>,
    /// The host class's registers by word address.
    host: [u32; 64],
    /// REPORT_SEMAPHORE_A-C of the 3D class.
    report: [u32; 3],
    /// DMA_SEMAPHORE_A, B and PAYLOAD of the copy class.
    dma: [u32; 3],
    /// Operations siicl does not perform, with their times, in the order they first came.
    pub skipped: Vec<(Skipped, u32)>,
}

impl Default for Semaphores {
    fn default() -> Self {
        Self::new(Box::new(|| 0))
    }
}

impl Semaphores {
    pub fn new(timestamp: Box<dyn FnMut() -> u64>) -> Semaphores {
        Semaphores {
            timestamp,
            host: [0; 64],
            report: [0; 3],
            dma: [0; 3],
            skipped: Vec::new(),
        }
    }

    /// Decodes words and calls sink with each release among their writes.
    pub fn run(&mut self, decoder: &mut Decoder, words: &[u32], mut sink: impl FnMut(Release)) {
        decoder.decode(words, |write| {
            if let Some(release) = self.write(write.target, write.method, write.value) {
                sink(release);
            }
        });
    }

    /// Counts an operation siicl does not perform.
    pub fn skip(&mut self, what: Skipped) {
        match self.skipped.iter_mut().find(|(k, _)| *k == what) {
            Some((_, n)) => *n += 1,
            None => self.skipped.push((what, 1)),
        }
    }

    /// "k xN, ..." of the skipped operations, in the order they first came.
    pub fn skipped_text(&self) -> String {
        let parts: Vec<String> = self
            .skipped
            .iter()
            .map(|(k, n)| format!("{k} x{n}"))
            .collect();
        parts.join(", ")
    }

    /// The payload and a timestamp, in the 16-byte structure of a four-word release.
    pub fn four_words(&mut self, payload: u32) -> [u8; 16] {
        let mut data = [0; 16];
        data[..4].copy_from_slice(&payload.to_le_bytes());
        data[8..].copy_from_slice(&(self.timestamp)().to_le_bytes());
        data
    }

    /// One method write that reached its engine (from the pushbuffer or from a macro).
    #[inline]
    pub fn write(&mut self, target: Target, method: u32, value: u32) -> Option<Release> {
        match target {
            Target::Host => {
                self.host[(method >> 2) as usize & 63] = value;
                match method {
                    HOST_SEMAPHORE_D | HOST_SEM_EXECUTE => self.execute_host(method, value),
                    _ => None,
                }
            }
            Target::Class(THREE_D) => match method {
                REPORT_SEMAPHORE_A..=REPORT_SEMAPHORE_C => {
                    self.report[((method - REPORT_SEMAPHORE_A) >> 2) as usize] = value;
                    None
                }
                REPORT_SEMAPHORE_D => self.execute_report(value),
                _ => None,
            },
            Target::Class(DMA) => match method {
                DMA_SEMAPHORE_A..=DMA_SEMAPHORE_PAYLOAD => {
                    self.dma[((method - DMA_SEMAPHORE_A) >> 2) as usize] = value;
                    None
                }
                DMA_LAUNCH => self.execute_dma(value),
                _ => None,
            },
            _ => None,
        }
    }

    fn host_register(&self, method: u32) -> u32 {
        self.host[(method >> 2) as usize]
    }

    fn address(upper: u32, lower: u32) -> u64 {
        ((upper & 0xFF) as u64) << 32 | (lower & 0xFFFF_FFFC) as u64
    }

    fn execute_host(&mut self, method: u32, value: u32) -> Option<Release> {
        if method == HOST_SEMAPHORE_D {
            let operation = value & 0x1F;
            if operation != 2 {
                // not RELEASE
                if !matches!(operation, 1 | 4 | 8) {
                    // acquires
                    self.skip(Skipped::HostOperation(operation));
                }
                return None;
            }
            let payload = self.host_register(HOST_SEMAPHORE_C);
            let address = Self::address(
                self.host_register(HOST_SEMAPHORE_A),
                self.host_register(HOST_SEMAPHORE_B),
            );
            return Some(if (value >> 24) & 1 != 0 {
                Release::new(address, &payload.to_le_bytes(), "host")
            } else {
                Release::new(address, &self.four_words(payload), "host")
            });
        }
        let operation = value & 7;
        if operation != 1 {
            // not RELEASE
            if operation == 6 {
                self.skip(Skipped::HostReduction);
            }
            return None;
        }
        let payload = self.host_register(HOST_SEM_PAYLOAD_LO) as u64
            | (self.host_register(HOST_SEM_PAYLOAD_HI) as u64) << 32;
        let mut data = [0; 16];
        let mut len = if (value >> 24) & 1 != 0 {
            data[..8].copy_from_slice(&payload.to_le_bytes());
            8
        } else {
            data[..4].copy_from_slice(&(payload as u32).to_le_bytes());
            4
        };
        if (value >> 25) & 1 != 0 {
            // with a timestamp, in a 16-byte structure
            data[8..].copy_from_slice(&(self.timestamp)().to_le_bytes());
            len = 16;
        }
        let address = Self::address(
            self.host_register(HOST_SEM_ADDR_HI),
            self.host_register(HOST_SEM_ADDR_LO),
        );
        Some(Release::new(address, &data[..len], "host"))
    }

    fn execute_report(&mut self, value: u32) -> Option<Release> {
        let operation = value & 3; // 0 RELEASE, 1 ACQUIRE, 2 REPORT_ONLY, 3 TRAP
        if operation == 1 || operation == 3 {
            return None;
        }
        let mut payload = self.report[2];
        let counter = (value >> 23) & 0x1F;
        if operation == 2 && counter != 0 {
            // a counter siicl does not keep: it reads zero
            self.skip(Skipped::Report3D(counter));
            payload = 0;
        }
        let address = Self::address(self.report[0], self.report[1]);
        Some(if (value >> 28) & 1 != 0 {
            Release::new(address, &payload.to_le_bytes(), "3D")
        } else {
            Release::new(address, &self.four_words(payload), "3D")
        })
    }

    fn execute_dma(&mut self, value: u32) -> Option<Release> {
        let kind = (value >> 3) & 3; // 0 none, 1 release one word, 2 release four words
        if kind == 0 {
            return None;
        }
        let payload = self.dma[2];
        let address = Self::address(self.dma[0], self.dma[1]);
        Some(if kind == 1 {
            Release::new(address, &payload.to_le_bytes(), "DMA")
        } else {
            Release::new(address, &self.four_words(payload), "DMA")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Flat;

    fn writes(decoder: &mut Decoder, words: &[u32]) -> Vec<(u8, u32, u32)> {
        let mut out = Vec::new();
        decoder.decode(words, |w| out.push((w.subchannel, w.method, w.value)));
        out
    }

    #[test]
    fn entries_round_trip_and_unpack_their_fields() {
        let entry = Entry {
            address: 0x10_2345_6780,
            words: 97,
            subroutine: true,
            sync: true,
        };
        let raw = entry.pack();
        assert!(raw & 0xFFFF_FFFF == 0x2345_6780 && (raw >> 32) & 0xFF == 0x10);
        assert!((raw >> 42) & 0x1F_FFFF == 97 && raw >> 63 == 1);
        let other = Entry {
            address: 0x1000,
            words: 5,
            subroutine: false,
            sync: false,
        };
        let mut data = raw.to_le_bytes().to_vec();
        data.extend_from_slice(&other.pack().to_le_bytes());
        assert_eq!(parse_entries(&data), [entry, other]);
    }

    #[test]
    fn methods_of_each_opcode_write_the_right_registers() {
        #[rustfmt::skip]
        let words = [
            header(INCREASING, 1, 0x200, 3), 10, 11, 12,
            header(NON_INCREASING, 2, 0x300, 2), 20, 21,
            header(INCREASE_ONCE, 3, 0x400, 3), 30, 31, 32,
            header(IMMEDIATE, 4, 0x500, 0x1ABC),
            0, // a no-op
        ];
        #[rustfmt::skip]
        let expected = [
            (1, 0x200, 10), (1, 0x204, 11), (1, 0x208, 12),
            (2, 0x300, 20), (2, 0x300, 21),
            (3, 0x400, 30), (3, 0x404, 31), (3, 0x404, 32),
            (4, 0x500, 0x1ABC),
        ];
        assert_eq!(writes(&mut Decoder::new(), &words), expected);
    }

    #[test]
    fn old_form_headers_and_the_end_of_a_segment() {
        let old_increasing = 2 << 18 | 5 << 13 | 0x600; // count in bits 18-28, byte address in bits 2-12
        let old_non_increasing = 2 << 29 | 1 << 18 | 0x700;
        let subdevice_mask = 1 << 16 | 0xFFF0; // opcode 0 with bits 16-17 set
        let words = [
            old_increasing,
            1,
            2,
            old_non_increasing,
            3,
            subdevice_mask,
            7 << 29,
            header(INCREASING, 0, 0x800, 1),
            4,
        ];
        assert_eq!(
            writes(&mut Decoder::new(), &words),
            [(5, 0x600, 1), (5, 0x604, 2), (0, 0x700, 3)]
        );
    }

    #[test]
    fn a_method_may_continue_into_the_next_segment() {
        let mut decoder = Decoder::new();
        assert_eq!(
            writes(&mut decoder, &[header(INCREASING, 0, 0x200, 3), 1]),
            [(0, 0x200, 1)]
        );
        assert_eq!(
            writes(&mut decoder, &[2, 3, header(IMMEDIATE, 0, 0x300, 9)]),
            [(0, 0x204, 2), (0, 0x208, 3), (0, 0x300, 9)]
        );
    }

    #[test]
    fn set_object_binds_subchannels_and_counts_go_by_class_and_method() {
        let mut decoder = Decoder::new();
        #[rustfmt::skip]
        let words = [
            header(INCREASING, 0, 0x0, 1), 0xC797, // SET_OBJECT: subchannel 0 is the 3D class
            header(INCREASING, 3, 0x0, 1), 0x902D, // subchannel 3 is 2D
            header(NON_INCREASING, 0, 0x1234, 2), 1, 2,
            header(IMMEDIATE, 3, 0x290, 1),
            header(IMMEDIATE, 5, 0x290, 1), // an unbound subchannel
            header(IMMEDIATE, 3, 0x8, 0),   // a host method (NOP), whatever the subchannel
            6 << 29,                        // a reserved opcode stops the segment
            header(IMMEDIATE, 3, 0x290, 1),
        ];
        writes(&mut decoder, &words);
        let bound: Vec<_> = (0..8)
            .filter_map(|s| decoder.binding(s).map(|c| (s, c)))
            .collect();
        assert_eq!(bound, [(0, 0xC797), (3, 0x902D)]);
        assert_eq!(
            decoder.counts(),
            [
                (Target::Host, 0x0, 2),
                (Target::Host, 0x8, 1),
                (Target::Unbound, 0x290, 1),
                (Target::Class(0x902D), 0x290, 1),
                (Target::Class(0xC797), 0x1234, 2),
            ]
        );
        assert_eq!(decoder.count(Target::Class(0xC797), 0x1234), 2);
        assert_eq!(decoder.errors, ["reserved opcode in word 0xc0000000"]);
        assert_eq!(
            decoder.summary(),
            "host: 0x0 x2, 0x8 x1; unbound: 0x290 x1; 2D 0x902d: 0x290 x1; 3D 0xc797: 0x1234 x2"
        );
        decoder.clear_counts();
        assert_eq!(decoder.summary(), "");
    }

    #[test]
    fn classes_without_a_table_are_counted_sparsely() {
        let mut decoder = Decoder::new();
        // Thousands of classes the decoder does not know, each bound and sent one method.
        let mut words = Vec::new();
        for class in 0x1000..0x2000 {
            words.extend([header(INCREASING, 1, 0x0, 1), class]);
            words.push(header(IMMEDIATE, 1, 0x200, 3));
        }
        words.extend([header(INCREASING, 2, 0x0, 1), 0xC797]);
        words.extend([
            header(IMMEDIATE, 2, 0x200, 1),
            header(IMMEDIATE, 1, 0x204, 5),
        ]);
        let written = writes(&mut decoder, &words);
        assert_eq!(written.len(), 0x1000 * 2 + 3);
        // Only the 3D class, which the decoder knows, has a table besides host and unbound.
        assert_eq!(decoder.tables.len(), 3);
        assert_eq!(decoder.sparse.len(), 0x1000 + 1);
        assert_eq!(decoder.count(Target::Class(0x1234), 0x200), 1);
        assert_eq!(decoder.count(Target::Class(0x1FFF), 0x204), 1);
        assert_eq!(decoder.count(Target::Class(0xC797), 0x200), 1);
        assert_eq!(decoder.count(Target::Class(0x2000), 0x200), 0);
        let counts = decoder.counts();
        assert_eq!(counts[0], (Target::Host, 0x0, 0x1001));
        assert_eq!(counts[1], (Target::Class(0x1000), 0x200, 1));
        assert_eq!(
            counts[counts.len() - 3..],
            [
                (Target::Class(0x1FFF), 0x200, 1),
                (Target::Class(0x1FFF), 0x204, 1),
                (Target::Class(0xC797), 0x200, 1),
            ]
        );
        assert!(
            decoder
                .summary()
                .ends_with("class 0x1fff: 0x200 x1, 0x204 x1; 3D 0xc797: 0x200 x1")
        );
        decoder.clear_counts();
        assert_eq!(decoder.summary(), "");
        assert_eq!(decoder.sparse.capacity(), 0);
    }

    #[test]
    fn segments_are_read_through_a_gpu_address_space() {
        let mut memory = Flat::new(0x1000, 12);
        let words = [header(IMMEDIATE, 0, 0x0, 0xA140), 7, 8];
        for (i, word) in words.iter().enumerate() {
            memory.bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let entry = |address, words| Entry {
            address,
            words,
            subroutine: false,
            sync: false,
        };
        let mut read = Vec::new();
        assert!(read_segment(&mut memory, &entry(0x1000, 3), &mut read));
        assert_eq!(read, words);
        assert!(!read_segment(&mut memory, &entry(0x9000, 2), &mut read));
    }

    fn four_words(payload: u32, stamp: u64) -> Vec<u8> {
        let mut data = payload.to_le_bytes().to_vec();
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&stamp.to_le_bytes());
        data
    }

    #[test]
    fn semaphore_releases_of_the_host_3d_and_copy_classes() {
        let stamp = 0x1234_5678_9ABC_u64;
        let mut semaphores = Semaphores::new(Box::new(move || stamp));
        #[rustfmt::skip]
        let words = [
            header(INCREASING, 0, 0x0, 1), 0xC797, // subchannel 0 is 3D, 4 is DMA
            header(INCREASING, 4, 0x0, 1), 0xC7B5,
            header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0004, 7, 2 | 1 << 24, // host: release 4 bytes
            header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0010, 8, 2,           // host: release 16 bytes
            header(INCREASING, 0, 0x10, 4), 0x10, 0x2000_0010, 9, 1,           // host: acquire, which does nothing
            header(INCREASING, 0, 0x1B00, 4), 0x10, 0x2000_0020, 2, 1 << 28,   // 3D: release one word
            header(INCREASING, 0, 0x1B00, 4), 0x10, 0x2000_0030, 3, 0,         // 3D: release four words
            header(IMMEDIATE, 0, 0x1B0C, 2 | 1 << 12), // 3D: report only, payload, four words
            header(INCREASING, 4, 0x240, 3), 0x10, 0x2000_0040, 5,
            header(IMMEDIATE, 4, 0x300, 1 << 3 | 1 << 8), // DMA: release one word after a copy
            header(INCREASING, 0, 0x5C, 5), 0x2000_0050, 0x10, 0xAABB, 0x1, 1 | 1 << 24 | 1 << 25, // host: 64-bit
        ];
        let mut releases = Vec::new();
        semaphores.run(&mut Decoder::new(), &words, |r| releases.push(r));
        let mut wide = 0x1_0000_AABB_u64.to_le_bytes().to_vec();
        wide.extend_from_slice(&stamp.to_le_bytes());
        assert_eq!(
            releases,
            [
                Release::new(0x10_2000_0004, &7u32.to_le_bytes(), "host"),
                Release::new(0x10_2000_0010, &four_words(8, stamp), "host"),
                Release::new(0x10_2000_0020, &2u32.to_le_bytes(), "3D"),
                Release::new(0x10_2000_0030, &four_words(3, stamp), "3D"),
                Release::new(0x10_2000_0030, &four_words(3, stamp), "3D"),
                Release::new(0x10_2000_0040, &5u32.to_le_bytes(), "DMA"),
                Release::new(0x10_2000_0050, &wide, "host"),
            ]
        );
        assert!(semaphores.skipped.is_empty());
        let release = Release::new(0x10_2000_0004, &7u32.to_le_bytes(), "host");
        assert_eq!(release.to_string(), "host 0x1020000004 <- 0x7");
        assert_eq!(
            releases[1].to_string(),
            "host 0x1020000010 <- 0x8 (16 bytes)"
        );
    }

    #[test]
    fn counters_siicl_does_not_keep_report_zero() {
        let mut semaphores = Semaphores::default();
        let words = [
            header(INCREASING, 1, 0x0, 1),
            0xC797,
            header(INCREASING, 1, 0x1B00, 4),
            0,
            0x100,
            9,
            2 | 5 << 23 | 1 << 28,
        ];
        let mut releases = Vec::new();
        semaphores.run(&mut Decoder::new(), &words, |r| releases.push(r));
        assert_eq!(releases, [Release::new(0x100, &[0; 4], "3D")]);
        assert_eq!(semaphores.skipped, [(Skipped::Report3D(5), 1)]);
        assert_eq!(semaphores.skipped_text(), "3D report 5 x1");
    }
}
