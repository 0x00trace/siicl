//! The GPU's engines, run on every submit of a channel's pushbuffer.
//!
//! An [`Executor`] follows one channel: the GPFIFO decoder (subchannel to class), the macro RAM, and
//! one engine per bound class. The 3D and compute engines keep a register file, apply the shadow RAM
//! control, run macros through [`crate::mme`] (a macro's emits re-enter the engine, its STATE reads
//! the registers), and turn the methods that do work (clears, draws, dispatches) into events for a
//! [`Backend`]. Inline-to-memory uploads and the copy engine ([`crate::gpucopy`]) write guest memory
//! directly. [`NullBackend`] only counts the events, and keeps them when asked to. Semaphore releases
//! still come from [`Semaphores`], which sees every write that reaches an engine, macro emits
//! included.
//!
//! This is the Python reference's `gpu.py`: the same events, counts and log text. Method numbers come
//! from NVIDIA's open class headers (clc797.h, clc7c0.h; MIT).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;

use crate::gpfifo::{self, Decoder, Release, Semaphores, Skipped, Target};
use crate::gpucopy::{self, InlineUpload};
use crate::memory::Memory;
use crate::mme::{Caller, MacroError, MacroHost, MacroRam};
use crate::surfaces::{self, SurfaceDesc};

pub const THREE_D: u16 = gpfifo::THREE_D;
pub const COMPUTE: u16 = gpfifo::COMPUTE;

// Methods both engines share.
/// The first and last of the instruction and start address RAM uploads.
pub const LOAD_MME_FIRST: u32 = 0x114;
pub const LOAD_MME_LAST: u32 = 0x120;
pub const SHADOW_RAM_CONTROL: u32 = 0x124;
pub const TRACK: u32 = 0;
pub const TRACK_WITH_FILTER: u32 = 1;
pub const PASSTHROUGH: u32 = 2;
pub const REPLAY: u32 = 3;

// 3D methods.
pub const SET_MME_MEM_ADDRESS_A: u32 = 0x550;
pub const SET_MME_MEM_ADDRESS_B: u32 = 0x554;
/// Reads words of memory into the running macro's parameters.
pub const MME_DMA_READ_FIFOED: u32 = 0x560;
pub const SET_INSTANCE_COUNT: u32 = 0x220;
/// A firmware call; it sets SET_MME_SHADOW_SCRATCH to 1 when it is done.
pub const SET_FALCON04: u32 = 0x2310;
pub const SET_MME_SHADOW_SCRATCH: u32 = 0x3400;
pub const DRAW_INDEX_BUFFER_BEGIN_END_A: u32 = 0x268;
pub const DRAW_INDEX_BUFFER_BEGIN_END_B: u32 = 0x26C;
pub const DRAW_VERTEX_ARRAY_BEGIN_END_A: u32 = 0x270;
pub const DRAW_VERTEX_ARRAY_BEGIN_END_B: u32 = 0x274;
/// The first colour target: A, B (the address), width, height, format, ...; the next one is 64
/// bytes on.
pub const SET_COLOR_TARGET_A: u32 = 0x800;
pub const COLOR_TARGETS: u32 = 8;
pub const COLOR_TARGET_STRIDE: u32 = 64;
pub const SET_VERTEX_ARRAY_START: u32 = 0xD74;
pub const DRAW_VERTEX_ARRAY: u32 = 0xD78;
/// Four words.
pub const SET_COLOR_CLEAR_VALUE: u32 = 0xD80;
pub const SET_Z_CLEAR_VALUE: u32 = 0xD90;
pub const SET_STENCIL_CLEAR_VALUE: u32 = 0xDA0;
pub const SET_ZT_A: u32 = 0xFE0;
pub const SET_ZT_B: u32 = 0xFE4;
/// The minimum in bits 15:0, the maximum in 31:16.
pub const SET_CLEAR_RECT_HORIZONTAL: u32 = 0xD6C;
pub const SET_CLEAR_RECT_VERTICAL: u32 = 0xD70;
/// Scissor 0.
pub const SET_SCISSOR_ENABLE: u32 = 0xE00;
pub const SET_SCISSOR_HORIZONTAL: u32 = 0xE04;
pub const SET_SCISSOR_VERTICAL: u32 = 0xE08;
/// Bit 4 clear rect, bit 8 scissor 0, bit 12 viewport clip 0.
pub const SET_CLEAR_SURFACE_CONTROL: u32 = 0x10F8;
pub const DRAW_VERTEX_ARRAY_INSTANCE_FIRST: u32 = 0x1214;
pub const DRAW_VERTEX_ARRAY_INSTANCE_SUBSEQUENT: u32 = 0x1218;
pub const DRAW_INLINE_INDEX4X8: u32 = 0x1304;
pub const DRAW_INLINE_INDEX: u32 = 0x15E8;
pub const DRAW_INLINE_INDEX2X16: u32 = 0x15F0;
pub const END: u32 = 0x1614;
pub const BEGIN: u32 = 0x1618;
/// The index buffer's address.
pub const SET_INDEX_BUFFER_A: u32 = 0x17C8;
pub const SET_INDEX_BUFFER_B: u32 = 0x17CC;
/// The index size, and the first index.
pub const SET_INDEX_BUFFER_E: u32 = 0x17D8;
pub const SET_INDEX_BUFFER_F: u32 = 0x17DC;
/// The count.
pub const DRAW_INDEX_BUFFER: u32 = 0x17E0;
/// For 32, 16 and 8 bit indices.
pub const DRAW_INDEX_BUFFER_INSTANCE_FIRST: [u32; 3] = [0x17E4, 0x17E8, 0x17EC];
pub const DRAW_INDEX_BUFFER_INSTANCE_SUBSEQUENT: [u32; 3] = [0x17F0, 0x17F4, 0x17F8];
pub const CLEAR_SURFACE: u32 = 0x19D0;
/// The size; B and C hold the address.
pub const SET_CONSTANT_BUFFER_SELECTOR_A: u32 = 0x2380;
pub const LOAD_CONSTANT_BUFFER_OFFSET: u32 = 0x238C;
/// The first of 16 load methods.
pub const LOAD_CONSTANT_BUFFER: u32 = 0x2390;
/// 32 bytes apart: VALID 0, SHADER_SLOT 8:4.
pub const BIND_GROUP_CONSTANT_BUFFER: u32 = 0x2410;
pub const BIND_GROUPS: u32 = 5;

// Compute methods.
/// The QMD address >> 8.
pub const SEND_PCAS_A: u32 = 0x2B4;
pub const SEND_SIGNALING_PCAS_B: u32 = 0x2BC;
pub const SEND_SIGNALING_PCAS2_B: u32 = 0x2C0;
/// Where the inline QMD is kept, >> 8.
pub const SET_INLINE_QMD_ADDRESS_A: u32 = 0x318;
pub const SET_INLINE_QMD_ADDRESS_B: u32 = 0x31C;
/// Loading the last word launches the inline QMD.
pub const LOAD_INLINE_QMD_DATA: u32 = 0x320;
pub const QMD_WORDS: usize = 64;
const LAST_INLINE_QMD_WORD: u32 = LOAD_INLINE_QMD_DATA + 4 * (QMD_WORDS as u32 - 1);
/// PCAS_ACTION values that launch the grid.
pub const PCAS2_SCHEDULES: [u32; 5] = [2, 3, 9, 10, 11];
/// The QMD's three semaphore releases, which the GPU carries out when the grid has finished: the
/// word each starts at. It holds the address's low word, then its high byte and the flags
/// (clc6c0qmd.h: ENABLE 23, REDUCTION_ENABLE 26, PAYLOAD64B 29, STRUCTURE_SIZE 31:30), then the
/// payload's two words.
pub const QMD_RELEASES: [usize; 3] = [24, 28, 52];
/// The structure sizes of a release.
pub const QMD_RELEASE_FOUR_WORDS: u32 = 0;
pub const QMD_RELEASE_ONE_WORD: u32 = 1;
pub const QMD_RELEASE_TWO_WORDS: u32 = 2;
// A QMD in memory runs once it is scheduled and its dependence count (DEPENDENCE_COUNTER, bits
// 157:142) is down to 0; DECREMENT_DEPENDENCE counts it down. When it has run, it can act on one
// dependent QMD (DEPENDENT_QMD0: the pointer >> 8 in word 15, then ENABLE bit 0 and ACTION bits 3:1
// of word 16).
pub const PCAS_DECREMENT_DEPENDENCE: u32 = 7;
pub const PCAS_INCREMENT_DEPENDENCE: u32 = 0xC;
pub const QMD_DEPENDENCE_WORD: usize = 4;
pub const QMD_DEPENDENCE_SHIFT: u32 = 14;
pub const QMD_DEPENDENT_POINTER: usize = 15;
pub const QMD_DEPENDENT_CONTROL: usize = 16;
pub const DEPENDENT_SCHEDULE: u32 = 1;
pub const DEPENDENT_INVALIDATE_COPY_SCHEDULE: u32 = 3;
pub const DEPENDENT_DECREMENT: u32 = 4;
/// Launches one method may start, so that QMDs scheduling each other stop.
pub const QMD_LAUNCH_LIMIT: usize = 1024;

/// Methods of the 3D class that only set state: stored, and not reported as unknown. Byte ranges,
/// end excluded.
pub const KNOWN_3D: &[(u32, u32)] = &[
    (0x100, 0x104), // no operation
    (0x110, 0x114), // wait for idle
    (0x124, 0x128), // shadow RAM control
    gpucopy::INLINE_METHODS[0],
    gpucopy::INLINE_METHODS[1],
    (0x200, 0x2E4), // instance count, root tables, cache invalidations, single-method draws
    (0x300, 0x308),
    (0x500, 0x570),   // MME memory address and DMA
    (0x600, 0x700),   // vertex stream sizes
    (0x800, 0xA00),   // colour targets
    (0xA00, 0xD00),   // viewports and their clips
    (0xD60, 0xDF0),   // clear rectangle and values, vertex array start and count, barriers
    (0xE00, 0xF00),   // scissors
    (0xFE0, 0x1000),  // depth target, surface clip
    (0x10F8, 0x10FC), // clear surface control
    (0x1140, 0x1148), // flush pending writes
    (0x1160, 0x11E0), // vertex attributes
    (0x1214, 0x1240), // vertex array draws, colour target select, depth target size, draw auto
    (0x1280, 0x1400), // cache invalidations, depth, stencil and blend state, inline indices
    (0x1420, 0x1430),
    (0x1530, 0x1580), // depth target select, render enable, sampler and header pools
    (0x15E0, 0x15F4), // inline indices
    (0x1610, 0x161C), // end, begin
    (0x17C8, 0x17FC), // index buffer and its draws
    (0x1900, 0x1960), // cull, front face
    (0x19D0, 0x19D4), // clear surface
    (0x1A00, 0x1A20), // colour target writes
    (0x1B00, 0x1B10), // report semaphore
    (0x1C00, 0x1D00), // vertex stream formats
    (0x1E00, 0x1F00), // per-target blending
    (0x2000, 0x2200), // pipeline shaders
    (0x2380, 0x2600), // constant buffer loads, bind groups
];
/// The same for the compute class.
pub const KNOWN_COMPUTE: &[(u32, u32)] = &[
    (0x100, 0x104),
    (0x110, 0x114),
    (0x124, 0x128),
    gpucopy::INLINE_METHODS[0],
    gpucopy::INLINE_METHODS[1],
    (0x2B4, 0x2C4), // PCAS
    (0x318, 0x420), // inline QMD
    (0x1B00, 0x1B10),
];

/// Method words: methods are byte addresses below 0x10000.
const REGS: usize = 0x4000;

/// An engine's register file: the last value written to each method, and which methods have been
/// written.
#[derive(Clone)]
pub struct Regs {
    values: Box<[u32; REGS]>,
    written: Box<[u64; REGS / 64]>,
}

impl Default for Regs {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Regs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.iter().map(|(m, v)| (format!("{m:#x}"), v)))
            .finish()
    }
}

impl Regs {
    pub fn new() -> Self {
        Regs {
            values: vec![0; REGS].into_boxed_slice().try_into().unwrap(),
            written: Box::new([0; REGS / 64]),
        }
    }

    /// The register of `method`, or None for one past the register file (a macro's STATE can name
    /// methods up to 0x3FFFC) or between registers: those read as never written.
    #[inline]
    fn index(method: u32) -> Option<usize> {
        let i = (method >> 2) as usize;
        (i < REGS && method & 3 == 0).then_some(i)
    }

    /// The value last written to `method`, 0 for one never written.
    #[inline]
    pub fn get(&self, method: u32) -> u32 {
        Self::index(method).map_or(0, |i| self.values[i])
    }

    /// Methods from the decoder and from macros are all below 0x10000.
    #[inline]
    pub fn set(&mut self, method: u32, value: u32) {
        let Some(i) = Self::index(method) else {
            return;
        };
        self.values[i] = value;
        self.written[i / 64] |= 1 << (i % 64);
    }

    /// Whether `method` has been written.
    pub fn contains(&self, method: u32) -> bool {
        Self::index(method).is_some_and(|i| self.written[i / 64] >> (i % 64) & 1 != 0)
    }

    /// The methods written and their values, in method order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..REGS)
            .filter(|&i| self.written[i / 64] >> (i % 64) & 1 != 0)
            .map(|i| ((i as u32) << 2, self.values[i]))
    }
}

/// The constant buffers bound on the 3D engine: bind group -> slot -> (GPU address, size).
pub type Cbufs = BTreeMap<u32, BTreeMap<u32, (u64, u32)>>;

/// A CLEAR_SURFACE.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clear {
    /// The CLEAR_SURFACE word: depth, stencil, RGBA enables, target, layer.
    pub flags: u32,
    pub color: [u32; 4],
    pub depth: u32,
    pub stencil: u32,
    /// GPU address of the selected colour target.
    pub color_address: u64,
    pub depth_address: u64,
    /// The selected colour target, if valid.
    pub color_surface: Option<SurfaceDesc>,
    pub depth_surface: Option<SurfaceDesc>,
    /// (x, y, width, height) when a clear rect or scissor limits it.
    pub rect: Option<(u32, u32, u32, u32)>,
}

impl Clear {
    /// A clear of no valid surface and no rectangle.
    pub fn new(
        flags: u32,
        color: [u32; 4],
        depth: u32,
        stencil: u32,
        color_address: u64,
        depth_address: u64,
    ) -> Self {
        Clear {
            flags,
            color,
            depth,
            stencil,
            color_address,
            depth_address,
            color_surface: None,
            depth_surface: None,
            rect: None,
        }
    }

    pub fn target(&self) -> u32 {
        self.flags >> 6 & 0xF
    }
}

/// A draw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draw {
    pub topology: u32,
    pub first: u32,
    pub count: u32,
    pub indexed: bool,
    pub instances: u32,
    pub index_address: u64,
    pub index_size: u32,
    /// Indices sent in the pushbuffer.
    pub inline: Vec<u32>,
}

impl Draw {
    /// A draw of one instance and no index buffer.
    pub fn new(topology: u32, first: u32, count: u32, indexed: bool) -> Self {
        Draw {
            topology,
            first,
            count,
            indexed,
            instances: 1,
            index_address: 0,
            index_size: 0,
            inline: Vec::new(),
        }
    }
}

/// What a compute launch's queue meta data (QMD, version 3) asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qmd {
    /// GPU address of the program's first instruction (no program header).
    pub program: u64,
    /// Thread blocks.
    pub grid: (u32, u32, u32),
    /// Threads per block.
    pub block: (u32, u32, u32),
    /// Bytes of shared memory per block.
    pub shared_size: u32,
    pub registers: u32,
    /// Slot -> (GPU address, size).
    pub cbufs: BTreeMap<u32, (u64, u32)>,
}

impl Qmd {
    pub fn parse(w: &[u32; QMD_WORDS]) -> Qmd {
        let cbufs = (0..8)
            .filter(|&i| w[20] >> i & 1 != 0)
            .map(|i| {
                let (low, high) = (w[32 + 2 * i as usize], w[33 + 2 * i as usize]);
                (
                    i,
                    (
                        u64::from(high & 0xFF) << 32 | u64::from(low),
                        (high >> 15) << 4,
                    ),
                )
            })
            .collect();
        Qmd {
            program: u64::from(w[49] & 0xFF) << 32 | u64::from(w[48]),
            grid: (w[12], w[13] & 0xFFFF, w[14] & 0xFFFF),
            block: (w[18] >> 16, w[19] & 0xFFFF, w[19] >> 16),
            shared_size: w[17] & 0x3FFFF,
            registers: w[20] >> 8 & 0x1FF,
            cbufs,
        }
    }
}

/// A compute launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// Where the queue meta data was read from, or where the inline QMD is kept. An inline QMD's
    /// address keeps every bit its two registers give, as the reference's does: past the 64 bits of
    /// a GPU address when the game sets the high bits of the first.
    pub qmd_address: u128,
    /// The inline QMD words the engine holds.
    pub qmd: [u32; QMD_WORDS],
    /// Launched by loading the inline QMD: `qmd` is what runs.
    pub inline: bool,
}

/// An event a [`NullBackend`] keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Clear(Clear),
    Draw(Draw),
    Dispatch(Dispatch),
}

impl Event {
    /// "clear", "draw" or "dispatch".
    pub fn kind(&self) -> &'static str {
        match self {
            Event::Clear(_) => "clear",
            Event::Draw(_) => "draw",
            Event::Dispatch(_) => "dispatch",
        }
    }
}

/// What the engines' work goes to: siicl's renderer, or a [`NullBackend`].
pub trait Backend {
    fn clear(&mut self, event: &Clear);
    /// A draw, with the 3D engine's registers and bound constant buffers at the draw.
    fn draw(&mut self, event: &Draw, regs: &Regs, cbufs: &Cbufs);
    /// A compute launch, with the compute engine's registers at the launch (texture pools).
    fn dispatch(&mut self, event: &Dispatch, regs: &Regs);
    /// Shows presented frame `number` if the backend can. Returns what it did, for the log.
    fn present(
        &mut self,
        _number: u64,
        _width: u32,
        _height: u32,
        _images: &[SurfaceDesc],
        _hint: u32,
    ) -> String {
        String::new()
    }
    /// A copy the copy engine launches, before it runs, for a backend that traces copies.
    fn copy_launched(
        &mut self,
        _source: u64,
        _target: u64,
        _count: u32,
        _lines: u32,
        _launch: u32,
    ) {
    }
}

impl<B: Backend + ?Sized> Backend for Box<B> {
    fn clear(&mut self, event: &Clear) {
        (**self).clear(event)
    }

    fn draw(&mut self, event: &Draw, regs: &Regs, cbufs: &Cbufs) {
        (**self).draw(event, regs, cbufs)
    }

    fn dispatch(&mut self, event: &Dispatch, regs: &Regs) {
        (**self).dispatch(event, regs)
    }

    fn present(
        &mut self,
        number: u64,
        width: u32,
        height: u32,
        images: &[SurfaceDesc],
        hint: u32,
    ) -> String {
        (**self).present(number, width, height, images, hint)
    }

    fn copy_launched(&mut self, source: u64, target: u64, count: u32, lines: u32, launch: u32) {
        (**self).copy_launched(source, target, count, lines, launch)
    }
}

/// Draws nothing: counts the events by kind, and with `record` also keeps them for whoever wants
/// to look at them, such as a test or a trace. A boot does not keep them, as they would grow with
/// every frame for the whole boot.
#[derive(Debug, Default)]
pub struct NullBackend {
    pub record: bool,
    pub events: Vec<Event>,
    pub counts: BTreeMap<&'static str, u64>,
}

impl NullBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// One that keeps the events.
    pub fn recording() -> Self {
        NullBackend {
            record: true,
            ..Self::default()
        }
    }

    fn event(&mut self, kind: &'static str, event: impl FnOnce() -> Event) {
        *self.counts.entry(kind).or_default() += 1;
        if self.record {
            self.events.push(event());
        }
    }
}

impl Backend for NullBackend {
    fn clear(&mut self, event: &Clear) {
        self.event("clear", || Event::Clear(event.clone()));
    }

    fn draw(&mut self, event: &Draw, _regs: &Regs, _cbufs: &Cbufs) {
        self.event("draw", || Event::Draw(event.clone()));
    }

    fn dispatch(&mut self, event: &Dispatch, _regs: &Regs) {
        self.event("dispatch", || Event::Dispatch(event.clone()));
    }
}

/// What stops a run of the engines, where the Python reference raises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// A macro ran away.
    Macro(MacroError),
    /// A copy the reference fails on, with its exception's message.
    Copy(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Macro(error) => error.fmt(f),
            Error::Copy(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

/// What an engine's methods reach outside the engine during a run: the semaphores, the backend,
/// GPU memory, and the executor's counts and log.
pub(crate) struct Ctx<'a> {
    pub(crate) semaphores: &'a mut Semaphores,
    backend: &'a mut dyn Backend,
    memory: &'a mut dyn Memory,
    counts: &'a mut BTreeMap<String, u64>,
    unknown: &'a mut HashMap<(u16, u32), u64>,
    notes: &'a mut Vec<String>,
    seen: &'a mut HashSet<String>,
    pub(crate) releases: &'a mut Vec<Release>,
    error: &'a mut Option<Error>,
}

impl Ctx<'_> {
    /// A write that reached its engine, for the semaphores.
    fn reached(&mut self, target: Target, method: u32, value: u32) {
        if let Some(release) = self.semaphores.write(target, method, value) {
            self.releases.push(release);
        }
    }

    fn clear(&mut self, event: &Clear) {
        self.count("clear");
        self.backend.clear(event);
    }

    fn draw(&mut self, event: &Draw, regs: &Regs, cbufs: &Cbufs) {
        self.count("draw");
        self.backend.draw(event, regs, cbufs);
    }

    fn dispatch(&mut self, event: &Dispatch, regs: &Regs) {
        self.count("dispatch");
        self.backend.dispatch(event, regs);
    }

    pub(crate) fn copy_launched(
        &mut self,
        source: u64,
        target: u64,
        count: u32,
        lines: u32,
        launch: u32,
    ) {
        self.backend
            .copy_launched(source, target, count, lines, launch);
    }

    pub(crate) fn note(&mut self, message: String) {
        self.notes.push(message);
    }

    /// A message given only the first time its key comes up.
    pub(crate) fn once(&mut self, key: &str, message: impl FnOnce() -> String) {
        if !self.seen.contains(key) {
            self.seen.insert(key.to_owned());
            self.note(message());
        }
    }

    fn unknown_method(&mut self, klass: u16, method: u32) {
        let times = self.unknown.entry((klass, method)).or_default();
        if *times == 0 {
            self.notes
                .push(format!("unknown method {klass:#x}:{method:#x}"));
        }
        *times += 1;
    }

    /// One more of `key` in the counts.
    pub(crate) fn count(&mut self, key: &str) {
        match self.counts.get_mut(key) {
            Some(n) => *n += 1,
            None => {
                self.counts.insert(key.to_owned(), 1);
            }
        }
    }

    /// `size` bytes of GPU memory at `address`, or None when any of them is not mapped (or a buffer
    /// can't hold them).
    pub(crate) fn read(&mut self, address: u64, size: u64) -> Option<Vec<u8>> {
        let mut data = surfaces::zeroed(usize::try_from(size).ok()?).ok()?;
        self.memory.read(address, &mut data).then_some(data)
    }

    /// Writes GPU memory: false when any of the bytes is not mapped.
    pub(crate) fn write(&mut self, address: u64, data: &[u8]) -> bool {
        self.memory.write(address, data)
    }

    /// The GPU time, for the releases that carry one.
    pub(crate) fn four_words(&mut self, payload: u32) -> [u8; 16] {
        self.semaphores.four_words(payload)
    }

    /// Stops the run: nothing more is written.
    pub(crate) fn fail(&mut self, error: Error) {
        if self.error.is_none() {
            *self.error = Some(error);
        }
    }
}

/// A class bound on the channel: its register file, and the macros, shadow RAM and actions of the 3D
/// and compute engines.
#[derive(Debug)]
pub struct Engine {
    /// The macro calls of a 3D or compute engine.
    pub caller: Option<Caller>,
    body: Body,
}

/// An engine but for its macro calls, which the methods a macro emits go to.
#[derive(Debug)]
struct Body {
    klass: u16,
    regs: Regs,
    /// The shadow RAM of a 3D or compute engine, and its control.
    shadow: Option<Box<(Regs, u32)>>,
    kind: Kind,
}

#[derive(Debug)]
enum Kind {
    /// A class with no actions, whose unknown methods are not reported.
    Other,
    ThreeD(Box<ThreeD>),
    Compute(Box<Compute>),
    /// The inline-to-memory class: uploads only.
    Inline(InlineUpload),
    /// The copy class: buffer and pitch-linear copies and fills. Its semaphore is [`Semaphores`]'.
    Copy,
}

impl Engine {
    fn new(klass: u16) -> Engine {
        let (caller, kind) = match klass {
            THREE_D => (Some(Caller::new(true)), Kind::ThreeD(Box::default())),
            COMPUTE => (Some(Caller::new(false)), Kind::Compute(Box::default())),
            gpucopy::INLINE => (None, Kind::Inline(InlineUpload::default())),
            gpucopy::COPY => (None, Kind::Copy),
            _ => (None, Kind::Other),
        };
        let shadow = caller.as_ref().map(|_| Box::new((Regs::new(), TRACK)));
        Engine {
            caller,
            body: Body {
                klass,
                regs: Regs::new(),
                shadow,
                kind,
            },
        }
    }

    pub fn klass(&self) -> u16 {
        self.body.klass
    }

    /// The register at method address `method`.
    pub fn state(&self, method: u32) -> u32 {
        self.body.regs.get(method)
    }

    pub fn regs(&self) -> &Regs {
        &self.body.regs
    }

    /// The shadow RAM of a 3D or compute engine.
    pub fn shadow(&self) -> Option<&Regs> {
        self.body.shadow.as_ref().map(|shadow| &shadow.0)
    }

    /// The constant buffers bound on the 3D engine.
    pub fn cbufs(&self) -> Option<&Cbufs> {
        match &self.body.kind {
            Kind::ThreeD(three_d) => Some(&three_d.cbufs),
            _ => None,
        }
    }

    fn write(&mut self, ram: &mut MacroRam, ctx: &mut Ctx<'_>, method: u32, value: u32) {
        if let Some(caller) = &mut self.caller {
            let mut host = Host {
                body: &mut self.body,
                ctx: &mut *ctx,
            };
            match caller.write(ram, &mut host, method, value) {
                Ok(true) => return,
                Ok(false) => {}
                Err(error) => return ctx.fail(Error::Macro(error)),
            }
        }
        self.body.write(ctx, method, value, None);
    }
}

/// A running macro's view of its engine: its STATE reads the registers, and its emits go into the
/// engine, not back to its caller.
struct Host<'h, 'a> {
    body: &'h mut Body,
    ctx: &'h mut Ctx<'a>,
}

impl MacroHost for Host<'_, '_> {
    fn state(&mut self, method: u32) -> u32 {
        self.body.regs.get(method)
    }

    fn emit(&mut self, method: u32, value: u32, params: &mut Vec<u32>) {
        self.body.write(self.ctx, method, value, Some(params));
    }

    fn note(&mut self, text: &str) {
        self.ctx.note(text.to_owned());
    }
}

impl Body {
    /// A method that reached the engine: from the pushbuffer, or emitted by a macro, whose
    /// parameters are `params`.
    fn write(
        &mut self,
        ctx: &mut Ctx<'_>,
        method: u32,
        mut value: u32,
        params: Option<&mut Vec<u32>>,
    ) {
        if ctx.error.is_some() {
            return;
        }
        if let Some(shadow) = &mut self.shadow {
            let (regs, mode) = &mut **shadow;
            if method == SHADOW_RAM_CONTROL {
                *mode = value & 3;
            } else if *mode == TRACK || *mode == TRACK_WITH_FILTER {
                regs.set(method, value);
            } else if *mode == REPLAY {
                value = regs.get(method);
            }
        }
        self.regs.set(method, value);
        ctx.reached(Target::Class(self.klass), method, value);
        let (acted, known) = match &mut self.kind {
            Kind::ThreeD(three_d) => (
                three_d.act(&mut self.regs, ctx, method, value, params),
                Some(KNOWN_3D),
            ),
            Kind::Compute(compute) => (
                compute.act(&self.regs, ctx, method, value),
                Some(KNOWN_COMPUTE),
            ),
            Kind::Inline(upload) => (
                upload.act(&self.regs, ctx, method, value),
                Some(gpucopy::KNOWN_INLINE),
            ),
            Kind::Copy => {
                let acted = method == gpucopy::COPY_LAUNCH_DMA;
                if acted {
                    gpucopy::copy(&self.regs, ctx, value);
                }
                (acted, Some(gpucopy::KNOWN_COPY))
            }
            Kind::Other => (false, None),
        };
        if !acted
            && let Some(known) = known
            && !known.iter().any(|&(a, b)| (a..b).contains(&method))
        {
            ctx.unknown_method(self.klass, method);
        }
    }
}

/// The GPU address in a register pair: the upper 8 bits in `upper`, the lower 32 in `lower`.
fn address(regs: &Regs, upper: u32, lower: u32) -> u64 {
    u64::from(regs.get(upper) & 0xFF) << 32 | u64::from(regs.get(lower))
}

/// The 3D engine's own state.
#[derive(Debug, Default)]
struct ThreeD {
    /// The BEGIN word of the draw being built.
    begin: Option<u32>,
    indexed: bool,
    inline: Vec<u32>,
    cbufs: Cbufs,
    upload: InlineUpload,
    /// The constant load offset's bits above the register's 32, which the reference's integer
    /// keeps: loads that run past 0xFFFF_FFFC go on being refused until the register is written.
    offset_high: u64,
}

impl ThreeD {
    /// Runs the action of `method`: false when it has none.
    fn act(
        &mut self,
        regs: &mut Regs,
        ctx: &mut Ctx<'_>,
        method: u32,
        value: u32,
        params: Option<&mut Vec<u32>>,
    ) -> bool {
        match method {
            BEGIN => {
                self.begin = Some(value);
                self.indexed = false;
                self.inline.clear();
            }
            END => self.end(regs, ctx),
            DRAW_INDEX_BUFFER => self.indexed = true,
            DRAW_INLINE_INDEX => self.inline.push(value),
            DRAW_INLINE_INDEX2X16 => self.inline.extend([value & 0xFFFF, value >> 16]),
            DRAW_INLINE_INDEX4X8 => self
                .inline
                .extend([0, 8, 16, 24].map(|s| value >> s & 0xFF)),
            // A draw in one method: the count, with the first element set before.
            DRAW_INDEX_BUFFER_BEGIN_END_B => {
                let first = regs.get(DRAW_INDEX_BUFFER_BEGIN_END_A);
                self.draw(regs, ctx, true, first, value, None, None, Vec::new());
            }
            DRAW_VERTEX_ARRAY_BEGIN_END_B => {
                let first = regs.get(DRAW_VERTEX_ARRAY_BEGIN_END_A);
                self.draw(regs, ctx, false, first, value, None, None, Vec::new());
            }
            CLEAR_SURFACE => self.clear(regs, ctx, value),
            MME_DMA_READ_FIFOED => read_fifoed(regs, ctx, value, params),
            // The macro that makes the call loops until the firmware reports it done.
            SET_FALCON04 => regs.set(SET_MME_SHADOW_SCRATCH, 1),
            DRAW_VERTEX_ARRAY_INSTANCE_FIRST | DRAW_VERTEX_ARRAY_INSTANCE_SUBSEQUENT => {
                let (first, count, topology) = (value & 0xFFFF, value >> 16 & 0xFFF, value >> 28);
                self.draw(
                    regs,
                    ctx,
                    false,
                    first,
                    count,
                    Some(topology),
                    None,
                    Vec::new(),
                );
            }
            m if DRAW_INDEX_BUFFER_INSTANCE_FIRST.contains(&m)
                || DRAW_INDEX_BUFFER_INSTANCE_SUBSEQUENT.contains(&m) =>
            {
                let size = [4, 2, 1][((m - DRAW_INDEX_BUFFER_INSTANCE_FIRST[0]) / 4 % 3) as usize];
                let (first, count, topology) = (value & 0xFFFF, value >> 16 & 0xFFF, value >> 28);
                self.draw(
                    regs,
                    ctx,
                    true,
                    first,
                    count,
                    Some(topology),
                    Some(size),
                    Vec::new(),
                );
            }
            m if (LOAD_CONSTANT_BUFFER..LOAD_CONSTANT_BUFFER + 4 * 16).contains(&m) => {
                load_constant(regs, ctx, &mut self.offset_high, value);
            }
            // Not an action: a write of the offset replaces all of it.
            LOAD_CONSTANT_BUFFER_OFFSET => {
                self.offset_high = 0;
                return false;
            }
            m if m >= BIND_GROUP_CONSTANT_BUFFER
                && (m - BIND_GROUP_CONSTANT_BUFFER).is_multiple_of(32)
                && (m - BIND_GROUP_CONSTANT_BUFFER) / 32 < BIND_GROUPS =>
            {
                self.bind_constant(regs, (m - BIND_GROUP_CONSTANT_BUFFER) / 32, value);
            }
            _ => return self.upload.act(regs, ctx, method, value),
        }
        true
    }

    fn bind_constant(&mut self, regs: &Regs, group: u32, value: u32) {
        let slots = self.cbufs.entry(group).or_default();
        let slot = value >> 4 & 0x1F;
        if value & 1 != 0 {
            slots.insert(slot, selected(regs));
        } else {
            slots.remove(&slot);
        }
    }

    fn end(&mut self, regs: &Regs, ctx: &mut Ctx<'_>) {
        if self.begin.is_none() {
            return;
        }
        if !self.inline.is_empty() {
            let inline = std::mem::take(&mut self.inline);
            let count = inline.len() as u32;
            self.draw(regs, ctx, true, 0, count, None, None, inline);
        } else if self.indexed {
            let (first, count) = (regs.get(SET_INDEX_BUFFER_F), regs.get(DRAW_INDEX_BUFFER));
            self.draw(regs, ctx, true, first, count, None, None, Vec::new());
        } else {
            let (first, count) = (
                regs.get(SET_VERTEX_ARRAY_START),
                regs.get(DRAW_VERTEX_ARRAY),
            );
            self.draw(regs, ctx, false, first, count, None, None, Vec::new());
        }
        self.begin = None;
        self.indexed = false;
        self.inline.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        regs: &Regs,
        ctx: &mut Ctx<'_>,
        indexed: bool,
        first: u32,
        count: u32,
        topology: Option<u32>,
        size: Option<u32>,
        inline: Vec<u32>,
    ) {
        let topology = topology.unwrap_or_else(|| self.begin.unwrap_or(regs.get(BEGIN)) & 0xFFFF);
        let index_size = size.unwrap_or(if indexed {
            1 << (regs.get(SET_INDEX_BUFFER_E) & 3)
        } else {
            0
        });
        let index_address = if indexed && inline.is_empty() {
            address(regs, SET_INDEX_BUFFER_A, SET_INDEX_BUFFER_B)
        } else {
            0
        };
        let event = Draw {
            topology,
            first,
            count,
            indexed,
            instances: regs.get(SET_INSTANCE_COUNT).max(1),
            index_address,
            index_size,
            inline,
        };
        ctx.draw(&event, regs, &self.cbufs);
    }

    fn clear(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, value: u32) {
        let index = value >> 6 & 0xF;
        let target = SET_COLOR_TARGET_A + COLOR_TARGET_STRIDE * index;
        let reg = |method| regs.get(method);
        let event = Clear {
            flags: value,
            color: [0, 1, 2, 3].map(|i| regs.get(SET_COLOR_CLEAR_VALUE + 4 * i)),
            depth: regs.get(SET_Z_CLEAR_VALUE),
            stencil: regs.get(SET_STENCIL_CLEAR_VALUE),
            color_address: address(regs, target, target + 4),
            depth_address: address(regs, SET_ZT_A, SET_ZT_B),
            color_surface: (value & 0x3C != 0)
                .then(|| surfaces::target_desc(reg, index))
                .flatten(),
            depth_surface: (value & 3 != 0)
                .then(|| surfaces::depth_desc(reg))
                .flatten(),
            rect: clear_rect(regs, ctx),
        };
        ctx.clear(&event);
    }
}

/// (address, size) of the constant buffer the selector names.
fn selected(regs: &Regs) -> (u64, u32) {
    let a = SET_CONSTANT_BUFFER_SELECTOR_A;
    (address(regs, a + 4, a + 8), regs.get(a) & 0x1FFFF)
}

/// A word written into the selected constant buffer at the load offset, which moves on.
fn load_constant(regs: &mut Regs, ctx: &mut Ctx<'_>, high: &mut u64, value: u32) {
    let (address, size) = selected(regs);
    let offset = *high << 32 | u64::from(regs.get(LOAD_CONSTANT_BUFFER_OFFSET));
    if offset + 4 > u64::from(size) || !ctx.write(address + offset, &value.to_le_bytes()) {
        ctx.once(&format!("constant load {address:#x}"), || {
            format!("constant buffer load at {address:#x}+{offset:#x} not written (size {size:#x})")
        });
    }
    let next = offset + 4;
    regs.set(LOAD_CONSTANT_BUFFER_OFFSET, next as u32);
    *high = next >> 32;
}

/// The rectangle the clear rect and scissor 0 limit a clear to, or None for all of it.
fn clear_rect(regs: &Regs, ctx: &mut Ctx<'_>) -> Option<(u32, u32, u32, u32)> {
    let control = regs.get(SET_CLEAR_SURFACE_CONTROL);
    let mut bounds = Vec::with_capacity(2);
    if control >> 4 & 1 != 0 {
        bounds.push((
            regs.get(SET_CLEAR_RECT_HORIZONTAL),
            regs.get(SET_CLEAR_RECT_VERTICAL),
        ));
    }
    if control >> 8 & 1 != 0 && regs.get(SET_SCISSOR_ENABLE) & 1 != 0 {
        bounds.push((
            regs.get(SET_SCISSOR_HORIZONTAL),
            regs.get(SET_SCISSOR_VERTICAL),
        ));
    }
    if control >> 12 & 1 != 0 {
        ctx.once("clear viewport clip", || {
            "clear limited to viewport 0: not applied".to_owned()
        });
    }
    let x0 = bounds.iter().map(|&(h, _)| h & 0xFFFF).max()?;
    let x1 = bounds.iter().map(|&(h, _)| h >> 16).min()?;
    let y0 = bounds.iter().map(|&(_, v)| v & 0xFFFF).max()?;
    let y1 = bounds.iter().map(|&(_, v)| v >> 16).min()?;
    Some((x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)))
}

/// Memory read into the running macro's parameters (`params`), which it loads next.
fn read_fifoed(regs: &Regs, ctx: &mut Ctx<'_>, length: u32, params: Option<&mut Vec<u32>>) {
    let address = u64::from(regs.get(SET_MME_MEM_ADDRESS_A) & 0x1FFFF) << 32
        | u64::from(regs.get(SET_MME_MEM_ADDRESS_B));
    let data = if length == 0 {
        Some(Vec::new())
    } else {
        ctx.read(address, 4 * u64::from(length))
    };
    match data {
        Some(data) => {
            if let Some(params) = params {
                params.extend(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| u32::from_le_bytes(*w)),
                );
            }
        }
        None => {
            ctx.note(format!(
                "MME read of {length} words at {address:#x} not mapped"
            ));
            if let Some(params) = params
                && params.try_reserve(length as usize).is_ok()
            {
                params.resize(params.len() + length as usize, 0);
            }
        }
    }
}

/// What an action does to a QMD in memory.
#[derive(Clone, Copy, Debug)]
enum Action {
    Schedule,
    Decrement,
    /// Not a dependent action: siicl's name for PCAS_INCREMENT_DEPENDENCE.
    Increment,
}

/// The compute engine's own state.
#[derive(Debug, Default)]
struct Compute {
    /// The QMDs in memory that an action has named and that haven't run: address -> (the dependence
    /// count left, scheduled). The count is read from the QMD when an action first names it.
    waiting: HashMap<u128, (u32, bool)>,
    upload: InlineUpload,
}

impl Compute {
    /// Runs the action of `method`: false when it has none.
    fn act(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, method: u32, value: u32) -> bool {
        match method {
            SEND_SIGNALING_PCAS_B => {
                if value >> 1 & 1 != 0 {
                    self.run(regs, ctx, Action::Schedule, None, None);
                }
            }
            SEND_SIGNALING_PCAS2_B => self.pcas2(regs, ctx, value),
            LAST_INLINE_QMD_WORD => self.launch_inline(regs, ctx),
            _ => return self.upload.act(regs, ctx, method, value),
        }
        true
    }

    fn pcas2(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, value: u32) {
        let action = value & 0xF;
        if PCAS2_SCHEDULES.contains(&action) {
            self.run(regs, ctx, Action::Schedule, None, None);
        } else if action == PCAS_DECREMENT_DEPENDENCE {
            self.run(regs, ctx, Action::Decrement, None, None);
        } else if action == PCAS_INCREMENT_DEPENDENCE {
            self.run(regs, ctx, Action::Increment, None, None);
        } else if action != 0 {
            // The invalidate, put, prefetch and reference count actions schedule nothing: count them.
            ctx.count(&format!("PCAS action {action:#x}"));
        }
    }

    /// Schedules the QMD at the address SEND_PCAS_A names (or at `address`), or counts it down, and
    /// runs what that makes ready, along with what the QMDs that run do to their dependents.
    /// `words` launches an inline QMD instead, at once.
    fn run(
        &mut self,
        regs: &Regs,
        ctx: &mut Ctx<'_>,
        action: Action,
        address: Option<u128>,
        mut words: Option<[u32; QMD_WORDS]>,
    ) {
        let address = address.unwrap_or(u128::from(regs.get(SEND_PCAS_A)) << 8);
        let mut todo = VecDeque::from([(action, address)]);
        let mut launches = 0;
        while let Some((action, address)) = todo.pop_front() {
            if words.is_none() {
                let entry = self.waiting.entry(address).or_insert_with(|| {
                    let count = read_qmd(ctx, address).map_or(0, |qmd| {
                        qmd[QMD_DEPENDENCE_WORD] >> QMD_DEPENDENCE_SHIFT & 0xFFFF
                    });
                    (count, false)
                });
                match action {
                    Action::Decrement => entry.0 = entry.0.saturating_sub(1),
                    Action::Increment => entry.0 = (entry.0 + 1).min(0xFFFF),
                    Action::Schedule => entry.1 = true,
                }
                if entry.0 != 0 || !entry.1 {
                    continue;
                }
                self.waiting.remove(&address);
            }
            if launches == QMD_LAUNCH_LIMIT {
                ctx.note(format!(
                    "QMDs launched each other {QMD_LAUNCH_LIMIT} times: siicl stopped them"
                ));
                return;
            }
            launches += 1;
            let Some(qmd) = launch(regs, ctx, address, words.take()) else {
                continue;
            };
            let control = qmd[QMD_DEPENDENT_CONTROL];
            if control & 1 != 0 {
                let dependent = control >> 1 & 7;
                let pointer = u128::from(qmd[QMD_DEPENDENT_POINTER]) << 8;
                match dependent {
                    DEPENDENT_SCHEDULE | DEPENDENT_INVALIDATE_COPY_SCHEDULE => {
                        todo.push_back((Action::Schedule, pointer));
                    }
                    DEPENDENT_DECREMENT => todo.push_back((Action::Decrement, pointer)),
                    _ => ctx.semaphores.skip(Skipped::QmdDependentAction(dependent)),
                }
            }
        }
    }

    fn launch_inline(&mut self, regs: &Regs, ctx: &mut Ctx<'_>) {
        let qmd = std::array::from_fn(|i| regs.get(LOAD_INLINE_QMD_DATA + 4 * i as u32));
        // As wide as the registers make it: the high bits of A are kept, as the reference does.
        let address = (u128::from(regs.get(SET_INLINE_QMD_ADDRESS_A)) << 32
            | u128::from(regs.get(SET_INLINE_QMD_ADDRESS_B)))
            << 8;
        self.run(regs, ctx, Action::Schedule, Some(address), Some(qmd));
    }
}

fn read_qmd(ctx: &mut Ctx<'_>, address: u128) -> Option<[u32; QMD_WORDS]> {
    let raw = ctx.read(u64::try_from(address).ok()?, 4 * QMD_WORDS as u64)?;
    Some(std::array::from_fn(|i| {
        u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
    }))
}

/// Runs a QMD: the dispatch, then its releases, read when it runs. Returns its words.
fn launch(
    regs: &Regs,
    ctx: &mut Ctx<'_>,
    address: u128,
    inline: Option<[u32; QMD_WORDS]>,
) -> Option<[u32; QMD_WORDS]> {
    let held = std::array::from_fn(|i| regs.get(LOAD_INLINE_QMD_DATA + 4 * i as u32));
    let event = Dispatch {
        qmd_address: address,
        qmd: held,
        inline: inline.is_some(),
    };
    ctx.dispatch(&event, regs);
    let qmd = inline.or_else(|| read_qmd(ctx, address));
    match &qmd {
        None => ctx.note(format!(
            "the QMD at {address:#x} is not mapped: its semaphores are not released"
        )),
        Some(qmd) => release(ctx, qmd),
    }
    qmd
}

/// The semaphore releases a launch's QMD asks for. siicl's work has finished by now, so they are
/// written with the submit's other releases.
fn release(ctx: &mut Ctx<'_>, qmd: &[u32; QMD_WORDS]) {
    for at in QMD_RELEASES {
        let [low, flags, payload_low, payload_high] =
            [qmd[at], qmd[at + 1], qmd[at + 2], qmd[at + 3]];
        if flags >> 23 & 1 == 0 {
            continue;
        }
        if flags >> 26 & 1 != 0 {
            ctx.semaphores.skip(Skipped::QmdReleaseReduction);
            continue;
        }
        let mut data = if flags >> 29 & 1 != 0 {
            (u64::from(payload_high) << 32 | u64::from(payload_low))
                .to_le_bytes()
                .to_vec()
        } else {
            payload_low.to_le_bytes().to_vec()
        };
        match flags >> 30 {
            QMD_RELEASE_FOUR_WORDS => {
                data.resize(8, 0);
                let stamped = ctx.four_words(0);
                data.extend_from_slice(&stamped[8..]);
            }
            QMD_RELEASE_TWO_WORDS => data.resize(8, 0),
            QMD_RELEASE_ONE_WORD => {}
            size => {
                ctx.semaphores.skip(Skipped::QmdReleaseStructure(size));
                continue;
            }
        }
        let address = u64::from(flags & 0xFF) << 32 | u64::from(low);
        ctx.releases.push(Release::new(address, &data, "compute"));
    }
}

/// Runs one channel's pushbuffer segments through its engines.
pub struct Executor<B: Backend = NullBackend> {
    pub decoder: Decoder,
    pub semaphores: Semaphores,
    pub backend: B,
    /// The macro RAM: code the channels of a group share, and this channel's data.
    pub ram: MacroRam,
    engines: BTreeMap<u16, Engine>,
    /// The events and other work since the last [`Executor::stats`], by kind.
    pub counts: BTreeMap<String, u64>,
    /// Writes of the methods the engines don't know, by class and method.
    pub unknown: HashMap<(u16, u32), u64>,
    /// Messages since the last [`Executor::stats`].
    pub notes: Vec<String>,
    /// The keys of the messages given once.
    seen: HashSet<String>,
}

impl Default for Executor<NullBackend> {
    fn default() -> Self {
        Executor::new(NullBackend::new())
    }
}

impl<B: Backend> Executor<B> {
    pub fn new(backend: B) -> Self {
        Executor {
            decoder: Decoder::new(),
            semaphores: Semaphores::default(),
            backend,
            ram: MacroRam::new(),
            engines: BTreeMap::new(),
            counts: BTreeMap::new(),
            unknown: HashMap::new(),
            notes: Vec::new(),
            seen: HashSet::new(),
        }
    }

    /// Runs pushbuffer words through the engines, which read and write GPU memory through
    /// `memory`. Returns the semaphore releases to write, or what stopped the run (as the reference
    /// raises): the writes after it are not run.
    pub fn run(&mut self, memory: &mut dyn Memory, words: &[u32]) -> Result<Vec<Release>, Error> {
        let mut releases = Vec::new();
        let mut error = None;
        let Executor {
            decoder,
            semaphores,
            backend,
            ram,
            engines,
            counts,
            unknown,
            notes,
            seen,
        } = self;
        let mut ctx = Ctx {
            semaphores,
            backend,
            memory,
            counts,
            unknown,
            notes,
            seen,
            releases: &mut releases,
            error: &mut error,
        };
        decoder.decode(words, |write| {
            if ctx.error.is_some() {
                return;
            }
            match write.target {
                Target::Class(klass) => engines
                    .entry(klass)
                    .or_insert_with(|| Engine::new(klass))
                    .write(ram, &mut ctx, write.method, write.value),
                target => ctx.reached(target, write.method, write.value),
            }
        });
        match error {
            Some(error) => Err(error),
            None => Ok(releases),
        }
    }

    /// Runs the macros of another RAM from now on, as a channel bound to another group does. The
    /// engines keep their state, and the channel its own data RAM.
    pub fn use_macros(&mut self, mut ram: MacroRam) {
        std::mem::swap(&mut ram.dram, &mut self.ram.dram);
        self.ram = ram;
    }

    /// The engine of a class, made when the class is first used.
    pub fn engine(&mut self, klass: u16) -> &mut Engine {
        self.engines
            .entry(klass)
            .or_insert_with(|| Engine::new(klass))
    }

    /// Shows presented frame `number`: the backend writes it out if it can. Returns what it did.
    pub fn present(
        &mut self,
        number: u64,
        width: u32,
        height: u32,
        images: &[SurfaceDesc],
        hint: u32,
    ) -> String {
        self.backend.present(number, width, height, images, hint)
    }

    /// The events and messages since the last call, for the submit's log line.
    pub fn stats(&mut self) -> String {
        const KINDS: [(&str, &str); 3] = [
            ("clear", "clears"),
            ("draw", "draws"),
            ("dispatch", "dispatches"),
        ];
        let shown: Vec<String> = KINDS
            .iter()
            .map(|(kind, name)| format!("{} {name}", self.counts.get(*kind).unwrap_or(&0)))
            .collect();
        let mut text = format!("gpu: {}", shown.join(", "));
        for (key, n) in &self.counts {
            if !KINDS.iter().any(|(kind, _)| kind == key) {
                text += &format!(", {key} x{n}");
            }
        }
        let (unknown, others): (Vec<&String>, Vec<&String>) = self
            .notes
            .iter()
            .partition(|note| note.starts_with("unknown method "));
        if !unknown.is_empty() {
            let shown: Vec<&str> = unknown
                .iter()
                .take(8)
                .map(|note| note.strip_prefix("unknown method ").unwrap_or(note))
                .collect();
            text += &format!(", new unknown methods {}", shown.join(" "));
            if unknown.len() > 8 {
                text += &format!(" (+{})", unknown.len() - 8);
            }
        }
        if !others.is_empty() {
            let others: Vec<&str> = others.iter().map(|note| note.as_str()).collect();
            text += &format!(", {}", others.join(", "));
        }
        self.counts.clear();
        self.notes.clear();
        text
    }
}
