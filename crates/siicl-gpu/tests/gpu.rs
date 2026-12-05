//! The GPU engines on synthetic pushbuffers: shadow RAM, macros, and the clear, draw and dispatch
//! events. The tests of the Python reference's `tests/test_gpu.py`, under the same names.

use std::collections::{BTreeMap, HashMap};

use siicl_gpu::engines::{self as gpu, Clear, Dispatch, Draw, Event, Executor, NullBackend, Qmd};
use siicl_gpu::gpfifo::{INCREASING, NON_INCREASING, Release, header};
use siicl_gpu::gpucopy;
use siicl_gpu::memory::Memory;
use siicl_gpu::mme::{
    self, IMM, IMMPAIR, LOAD0, LOAD1, MacroRam, OUT_ALU0, OUT_IMM0, OUT_IMM1, ZERO,
};
use siicl_gpu::testkit::{A0, O0, alu, emit_method, emit_reg, inst, one, out, program, put};

/// The subchannels the tests bind.
const THREE_D: u32 = 0;
const COMPUTE: u32 = 1;

fn bind() -> Vec<u32> {
    vec![
        header(INCREASING, THREE_D, 0, 1),
        gpu::THREE_D.into(),
        header(INCREASING, COMPUTE, 0, 1),
        gpu::COMPUTE.into(),
    ]
}

fn write(subchannel: u32, method: u32, values: &[u32]) -> Vec<u32> {
    let mut words = vec![header(INCREASING, subchannel, method, values.len() as u32)];
    words.extend_from_slice(values);
    words
}

/// Loads a macro through the instruction and start address RAM methods.
fn upload(slot: u32, words: &[u32], start: u32) -> Vec<u32> {
    let mut out = write(THREE_D, 0x114, &[start]);
    out.push(header(NON_INCREASING, THREE_D, 0x118, words.len() as u32));
    out.extend_from_slice(words);
    out.extend(write(THREE_D, 0x11C, &[slot]));
    out.extend(write(THREE_D, 0x120, &[start]));
    out
}

fn call(slot: u32, params: &[u32]) -> Vec<u32> {
    let mut words = write(THREE_D, mme::CALL_MACRO + 8 * slot, &params[..1]);
    if params.len() > 1 {
        let data = mme::CALL_MACRO + 8 * slot + 4;
        words.push(header(
            NON_INCREASING,
            THREE_D,
            data,
            params.len() as u32 - 1,
        ));
        words.extend_from_slice(&params[1..]);
    }
    words
}

/// Memory as the Python tests' dictionaries give it: a read at an address of the map gets the
/// bytes put there, and nothing else is mapped.
#[derive(Default)]
struct Pages(HashMap<u64, Vec<u8>>);

impl Memory for Pages {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
        match self.0.get(&address) {
            Some(bytes) if bytes.len() >= out.len() => {
                out.copy_from_slice(&bytes[..out.len()]);
                true
            }
            _ => false,
        }
    }

    fn write(&mut self, _address: u64, _data: &[u8]) -> bool {
        false
    }
}

/// Memory that keeps what is written to it, by address, and has nothing to read.
#[derive(Default)]
struct Written(BTreeMap<u64, Vec<u8>>);

impl Memory for Written {
    fn read(&mut self, _address: u64, _out: &mut [u8]) -> bool {
        false
    }

    fn write(&mut self, address: u64, data: &[u8]) -> bool {
        self.0.insert(address, data.to_vec());
        true
    }
}

fn words(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.concat()
}

fn run_with(memory: &mut dyn Memory, parts: &[Vec<u32>]) -> (Executor, Vec<Release>) {
    let mut executor = Executor::new(NullBackend::recording());
    let mut all = bind();
    all.extend(words(parts));
    let releases = executor.run(memory, &all).unwrap();
    (executor, releases)
}

fn run(parts: &[Vec<u32>]) -> (Executor, Vec<Release>) {
    run_with(&mut Pages::default(), parts)
}

fn released(releases: &[Release]) -> Vec<(u64, Vec<u8>, &'static str)> {
    releases
        .iter()
        .map(|r| (r.address, r.data().to_vec(), r.source))
        .collect()
}

fn starved(executor: &mut Executor) -> bool {
    let engine = executor.engine(gpu::THREE_D);
    engine
        .caller
        .as_ref()
        .unwrap()
        .starved
        .iter()
        .any(|&n| n != 0)
}

#[test]
fn test_the_shadow_ram_tracks_passes_and_replays_writes() {
    let (mut executor, _) = run(&[
        write(THREE_D, 0x124, &[gpu::TRACK]),
        write(THREE_D, 0xD90, &[5]),
        write(THREE_D, 0x124, &[gpu::PASSTHROUGH]),
        write(THREE_D, 0xD90, &[9]), // reaches the register, not the shadow
    ]);
    let engine = executor.engine(gpu::THREE_D);
    assert_eq!(engine.state(0xD90), 9);
    assert_eq!(engine.shadow().unwrap().get(0xD90), 5);
    let replay = words(&[
        write(THREE_D, 0x124, &[gpu::REPLAY]),
        write(THREE_D, 0xD90, &[123]),
    ]);
    executor.run(&mut Pages::default(), &replay).unwrap();
    // the shadow value replaces the written one
    assert_eq!(executor.engine(gpu::THREE_D).state(0xD90), 5);
    assert!(!executor.stats().contains("unknown"));
}

#[test]
fn test_an_uploaded_macro_reads_registers_and_its_emits_reach_the_engine() {
    // R1 = state(0xD90); emit R1 + the parameter to 0x1A08.
    let macro_ = program(
        &[
            one(alu(mme::STATE, 1, ZERO, IMM, 0xD90 >> 2)),
            inst(
                alu(mme::ADD, ZERO, 1, LOAD0, 0),
                put(emit_method(0x1A08, 0)),
                out(OUT_IMM1, OUT_ALU0),
                O0,
            ),
        ],
        true,
    );
    let (mut executor, _) = run(&[
        upload(5, &macro_, 0),
        write(THREE_D, 0xD90, &[100]),
        call(5, &[7]),
    ]);
    let engine = executor.engine(gpu::THREE_D);
    assert_eq!(engine.state(0x1A08), 107);
    assert_eq!(engine.caller.as_ref().unwrap().calls[5], 1);
}

#[test]
fn test_an_empty_loop_takes_no_parameters_and_the_macro_does_not_starve() {
    // Emit as many parameters to 0x1A00 as the first one says, then 7 to 0x1A04.
    let macro_ = program(
        &[
            one(alu(mme::LOOP, ZERO, LOAD0, ZERO, 2)),
            emit_reg(LOAD0, 0x1A00),
            inst(
                put(7),
                put(emit_method(0x1A04, 0)),
                out(OUT_IMM1, OUT_IMM0),
                O0,
            ),
        ],
        true,
    );
    let (mut executor, _) = run(&[
        upload(2, &macro_, 0),
        call(2, &[0]),
        write(THREE_D, 0x1A0C, &[1]),
    ]);
    let engine = executor.engine(gpu::THREE_D);
    assert!(!engine.regs().contains(0x1A00));
    assert_eq!(engine.state(0x1A04), 7);
    assert!(!starved(&mut executor));
    let again = words(&[call(2, &[2, 11, 12]), write(THREE_D, 0x1A0C, &[1])]);
    executor.run(&mut Pages::default(), &again).unwrap();
    assert_eq!(executor.engine(gpu::THREE_D).state(0x1A00), 12);
    assert!(!starved(&mut executor));
}

#[test]
fn test_a_macro_releases_the_report_semaphore() {
    let first = inst(
        alu(mme::ADD, ZERO, LOAD0, ZERO, 0),
        put(emit_method(0x1B00, 1)),
        out(OUT_IMM1, OUT_ALU0),
        O0,
    );
    let rest = inst(
        alu(mme::ADD, ZERO, LOAD0, ZERO, 0),
        A0,
        out(0, OUT_ALU0),
        O0,
    );
    let (_, releases) = run(&[
        upload(9, &program(&[first, rest, rest, rest], true), 0),
        call(9, &[0x10, 0x800, 2, 1 << 28]), // a one-word release
    ]);
    assert_eq!(
        released(&releases),
        [(0x10_0000_0800, 2u32.to_le_bytes().to_vec(), "3D")]
    );
}

#[test]
fn test_a_macro_reads_its_parameters_from_memory() {
    // Emit the two parameters to the MME memory address, read two words, and emit them to 0x1A00
    // and 0x1A04.
    let macro_ = program(
        &[
            emit_reg(LOAD0, gpu::SET_MME_MEM_ADDRESS_A),
            emit_reg(LOAD0, gpu::SET_MME_MEM_ADDRESS_B),
            inst(
                put(emit_method(gpu::MME_DMA_READ_FIFOED, 0)),
                put(2),
                out(OUT_IMM0, OUT_IMM1),
                O0,
            ),
            emit_reg(LOAD0, 0x1A00),
            emit_reg(LOAD0, 0x1A04),
        ],
        true,
    );
    let mut memory = Pages::default();
    memory.0.insert(
        0x1_2345_6000,
        [21u32.to_le_bytes(), 22u32.to_le_bytes()].concat(),
    );
    let (mut executor, _) = run_with(
        &mut memory,
        &[upload(4, &macro_, 0), call(4, &[1, 0x2345_6000])],
    );
    let engine = executor.engine(gpu::THREE_D);
    assert_eq!((engine.state(0x1A00), engine.state(0x1A04)), (21, 22));
    assert!(!starved(&mut executor));
    executor.run(&mut memory, &call(4, &[1, 0x1000])).unwrap();
    assert!(
        executor
            .stats()
            .contains("MME read of 2 words at 0x100001000 not mapped")
    );
}

#[test]
fn test_a_macro_waits_for_the_firmware_call_it_made() {
    // Clear the scratch register, make the call, then loop until the register reads 1.
    let scratch = gpu::SET_MME_SHADOW_SCRATCH;
    let macro_ = program(
        &[
            inst(
                put(emit_method(scratch, 0)),
                A0,
                out(OUT_IMM0, OUT_ALU0),
                O0,
            ),
            inst(
                put(emit_method(gpu::SET_FALCON04, 0)),
                A0,
                out(OUT_IMM0, OUT_ALU0),
                O0,
            ),
            inst(
                alu(mme::STATE, 1, ZERO, IMM, i64::from(scratch >> 2)),
                alu(mme::ADD, 2, 2, IMM, 1),
                O0,
                O0,
            ),
            // branch back (an offset of -1 in 13 bits) while r1 != 1
            inst(alu(mme::BEQ, ZERO, 1, IMMPAIR, 0x1FFF), put(1), O0, O0),
            inst(
                alu(mme::ADD, ZERO, 2, ZERO, 0),
                put(emit_method(0x1A08, 0)),
                out(OUT_IMM1, OUT_ALU0),
                O0,
            ),
        ],
        true,
    );
    let (mut executor, _) = run(&[upload(6, &macro_, 0), call(6, &[0])]);
    assert_eq!(executor.engine(gpu::THREE_D).state(0x1A08), 1); // one pass of the loop
}

#[test]
fn test_a_macro_loop_feeds_a_whole_inline_upload() {
    // LINE_LENGTH_IN = 4 * count, one line, to 0x5000; then `count` passes that emit a data word
    // each. The loop's back branch carries the end mark, as the last instruction but one.
    let macro_ = program(
        &[
            inst(
                alu(mme::ADD, 0, LOAD0, ZERO, 0),
                put(emit_method(gpucopy::LINE_LENGTH_IN, 1)),
                out(OUT_IMM1, 0),
                O0,
            ),
            inst(
                alu(mme::SLL, 1, 0, IMM, 2),
                put(1),
                out(0, OUT_ALU0),
                out(0, OUT_IMM1),
            ),
            inst(put(0), put(0x5000), out(0, OUT_IMM0), out(0, OUT_IMM1)),
            inst(
                put(emit_method(gpucopy::LAUNCH_DMA, 0)),
                put(1),
                out(OUT_IMM0, OUT_IMM1),
                O0,
            ),
            inst(
                put(emit_method(gpucopy::LOAD_INLINE_DATA, 0)),
                A0,
                out(OUT_IMM0, 0),
                O0,
            ),
            inst(alu(mme::ADD, 0, 0, IMM, -1), A0, out(0, OUT_ALU0), O0),
            // branch back (an offset of -1 in 13 bits) while r0 != 0
            one(alu(mme::BEQ, ZERO, 0, ZERO, 0x1FFF)),
        ],
        true,
    );
    let mut written = Written::default();
    let (mut executor, _) = run_with(&mut written, &[upload(7, &macro_, 0), call(7, &[3])]);
    let expected: Vec<u8> = [2u32, 1, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(written.0, BTreeMap::from([(0x5000, expected)]));
    assert!(!executor.stats().contains("cut short"));
}

#[test]
fn test_a_clear_reports_its_values_and_targets() {
    let (mut executor, _) = run(&[
        write(
            THREE_D,
            gpu::SET_COLOR_TARGET_A + 2 * 64,
            &[0x12, 0x3400_0000],
        ),
        write(THREE_D, gpu::SET_COLOR_CLEAR_VALUE, &[1, 2, 3, 4]),
        write(THREE_D, gpu::SET_Z_CLEAR_VALUE, &[0x3F80_0000]),
        write(THREE_D, gpu::SET_STENCIL_CLEAR_VALUE, &[0x80]),
        write(THREE_D, gpu::SET_ZT_A, &[0x13, 0x5600_0000]),
        write(THREE_D, gpu::CLEAR_SURFACE, &[2 << 6 | 0x3D]),
    ]);
    let event = Clear::new(
        2 << 6 | 0x3D,
        [1, 2, 3, 4],
        0x3F80_0000,
        0x80,
        0x12_3400_0000,
        0x13_5600_0000,
    );
    assert_eq!(event.target(), 2);
    assert_eq!(executor.backend.events, [Event::Clear(event)]);
    assert_eq!(executor.stats(), "gpu: 1 clears, 0 draws, 0 dispatches");
}

#[test]
fn test_the_null_backend_of_a_boot_counts_its_events_without_keeping_them() {
    let clear = write(THREE_D, gpu::CLEAR_SURFACE, &[0x3C]);
    let mut executor = Executor::default();
    let words = [bind(), clear.clone(), clear.clone(), clear.clone()].concat();
    executor.run(&mut Pages::default(), &words).unwrap();
    assert!(executor.backend.events.is_empty());
    assert_eq!(executor.backend.counts, BTreeMap::from([("clear", 3)]));
    let (executor, _) = run(&[clear]); // a test asks for them
    assert_eq!(executor.backend.events.len(), 1);
    assert_eq!(executor.backend.counts, BTreeMap::from([("clear", 1)]));
}

#[test]
fn test_draws_between_begin_and_end() {
    let (executor, _) = run(&[
        write(THREE_D, gpu::BEGIN, &[4]),
        write(THREE_D, gpu::SET_VERTEX_ARRAY_START, &[10, 30]),
        write(THREE_D, gpu::END, &[0]),
        write(THREE_D, gpu::SET_INSTANCE_COUNT, &[3]),
        write(THREE_D, gpu::SET_INDEX_BUFFER_A, &[1, 0x2000]),
        write(THREE_D, gpu::SET_INDEX_BUFFER_E, &[2, 6]),
        write(THREE_D, gpu::BEGIN, &[5]),
        write(THREE_D, gpu::DRAW_INDEX_BUFFER, &[12]),
        write(THREE_D, gpu::END, &[0]),
        write(THREE_D, gpu::BEGIN, &[1]),
        write(THREE_D, gpu::DRAW_INLINE_INDEX2X16, &[0x0002_0001]),
        write(THREE_D, gpu::DRAW_INLINE_INDEX, &[3]),
        write(THREE_D, gpu::END, &[0]),
    ]);
    let [
        Event::Draw(vertices),
        Event::Draw(indexed),
        Event::Draw(inline),
    ] = &executor.backend.events[..]
    else {
        panic!("three draws: {:?}", executor.backend.events);
    };
    assert_eq!(*vertices, Draw::new(4, 10, 30, false));
    let want = Draw {
        instances: 3,
        index_address: 0x1_0000_2000,
        index_size: 4,
        ..Draw::new(5, 6, 12, true)
    };
    assert_eq!(*indexed, want);
    assert_eq!(
        (
            inline.topology,
            inline.count,
            &inline.inline[..],
            inline.index_address
        ),
        (1, 3, &[1, 2, 3][..], 0)
    );
}

#[test]
fn test_single_method_draws() {
    let (executor, _) = run(&[
        write(
            THREE_D,
            gpu::DRAW_VERTEX_ARRAY_INSTANCE_FIRST,
            &[8 | 20 << 16 | 4 << 28],
        ),
        write(THREE_D, gpu::SET_INDEX_BUFFER_A, &[0, 0x4000]),
        write(
            THREE_D,
            gpu::DRAW_INDEX_BUFFER_INSTANCE_FIRST[1],
            &[2 | 9 << 16 | 5 << 28],
        ),
        write(THREE_D, gpu::BEGIN, &[6]),
        write(THREE_D, gpu::DRAW_VERTEX_ARRAY_BEGIN_END_A, &[3, 15]),
    ]);
    let indexed = Draw {
        index_address: 0x4000,
        index_size: 2,
        ..Draw::new(5, 2, 9, true)
    };
    assert_eq!(
        executor.backend.events,
        [
            Event::Draw(Draw::new(4, 8, 20, false)),
            Event::Draw(indexed),
            Event::Draw(Draw::new(6, 3, 15, false)),
        ]
    );
}

fn dispatches(executor: &Executor) -> Vec<&Dispatch> {
    executor
        .backend
        .events
        .iter()
        .map(|event| match event {
            Event::Dispatch(dispatch) => dispatch,
            other => panic!("not a dispatch: {other:?}"),
        })
        .collect()
}

#[test]
fn test_compute_schedules_dispatch_and_dependence_actions_are_counted() {
    let (mut executor, _) = run(&[
        write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA, &[0xA, 0xB, 0xC]),
        write(COMPUTE, gpu::SEND_PCAS_A, &[0x1234]),
        write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[3]),
        write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[0xD]),
    ]);
    let events = dispatches(&executor);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].qmd_address, 0x12_3400);
    assert_eq!(events[0].qmd[..4], [0xA, 0xB, 0xC, 0]);
    assert_eq!(events[0].qmd.len(), gpu::QMD_WORDS);
    assert_eq!(
        executor.stats(),
        "gpu: 0 clears, 0 draws, 1 dispatches, PCAS action 0xd x1, \
         the QMD at 0x123400 is not mapped: its semaphores are not released"
    );
}

/// Version-3 QMD words for a launch: `cbufs` maps slot -> (address, size).
fn qmd_words(
    program: u64,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    registers: u32,
    cbufs: &[(u32, (u64, u32))],
) -> [u32; gpu::QMD_WORDS] {
    let mut words = [0; gpu::QMD_WORDS];
    words[12..15].copy_from_slice(&grid);
    words[17] = shared;
    words[18] = block[0] << 16 | 0xFF30;
    words[19] = block[2] << 16 | block[1];
    words[20] = registers << 8 | cbufs.iter().map(|&(slot, _)| 1 << slot).sum::<u32>();
    for &(slot, (address, size)) in cbufs {
        words[32 + 2 * slot as usize] = address as u32;
        words[33 + 2 * slot as usize] = (size >> 4) << 15 | (address >> 32) as u32;
    }
    words[48] = program as u32;
    words[49] = (program >> 32) as u32;
    words
}

/// QMD words with release 0 (one word, payload 2), release 1 (four words with a timestamp, payload
/// 7) and release 2 (a reduction, which siicl doesn't perform), after the grid has run.
fn with_releases(mut words: [u32; gpu::QMD_WORDS]) -> [u32; gpu::QMD_WORDS] {
    words[24..27].copy_from_slice(&[0x2B010, 0x20 | 1 << 23 | 1 << 30, 2]);
    words[28..31].copy_from_slice(&[0x6000, 1 << 23, 7]);
    words[52..55].copy_from_slice(&[0x7000, 1 << 23 | 1 << 26 | 1 << 30, 1]);
    words
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn released_by_qmds() -> Vec<Release> {
    vec![
        Release::new(0x20_0002_B010, &2u32.to_le_bytes(), "compute"),
        Release::new(0x6000, &bytes(&[7, 0, 0, 0]), "compute"),
    ]
}

#[test]
fn test_a_launch_from_memory_releases_the_semaphores_of_its_qmd() {
    let words = with_releases([0; gpu::QMD_WORDS]);
    let mut memory = Pages::default();
    memory.0.insert(0x5000_0100, bytes(&words));
    let (executor, releases) = run_with(
        &mut memory,
        &[
            write(COMPUTE, gpu::SEND_PCAS_A, &[0x50_0001]),
            write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[3]),
            // a dependence action: no second launch
            write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[7]),
        ],
    );
    assert_eq!(releases, released_by_qmds());
    assert_eq!(
        executor.semaphores.skipped_text(),
        "QMD release reduction x1"
    );
}

#[test]
fn test_a_launch_from_an_unmapped_qmd_releases_nothing_and_says_so() {
    let (executor, releases) = run(&[
        write(COMPUTE, gpu::SEND_PCAS_A, &[0x50_0001]),
        write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[3]),
    ]);
    assert!(releases.is_empty());
    assert!(
        executor
            .notes
            .join("; ")
            .contains("the QMD at 0x50000100 is not mapped")
    );
}

#[test]
fn test_an_inline_launch_releases_the_semaphores_of_its_qmd() {
    let words = with_releases(qmd_words(0x12_3456_7800, [1, 1, 1], [32, 1, 1], 0, 16, &[]));
    let (_, releases) = run(&[write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA, &words)]);
    assert_eq!(releases, released_by_qmds());
}

fn pcas(address: u64, action: u32) -> Vec<u32> {
    words(&[
        write(COMPUTE, gpu::SEND_PCAS_A, &[(address >> 8) as u32]),
        write(COMPUTE, gpu::SEND_SIGNALING_PCAS2_B, &[action]),
    ])
}

/// A QMD in memory that waits for `count` decrements, releases `payload` at 0x6000 and then does
/// `action` (4 decrements the dependence count, 1 schedules) to the QMD at `dependent`.
fn chained_qmd(dependent: u64, payload: u32, count: u32, action: u32) -> Vec<u8> {
    let mut words = [0; gpu::QMD_WORDS];
    words[4] = count << 14;
    words[15] = (dependent >> 8) as u32;
    words[16] = 1 | action << 1;
    words[24..27].copy_from_slice(&[0x6000, 1 << 23 | 1 << 30, payload]);
    bytes(&words)
}

#[test]
fn test_a_launch_waits_for_its_dependence_count_and_counts_down_its_dependent() {
    let (a, b, c) = (0x5000_0000, 0x5000_0100, 0x5000_0200);
    let mut memory = Pages::default();
    memory.0.insert(a, chained_qmd(b, 0, 2, 4));
    memory.0.insert(b, chained_qmd(c, 0, 2, 4));
    memory.0.insert(c, chained_qmd(a, 0, 2, 4));
    let (mut executor, releases) = run_with(&mut memory, &[pcas(a, 3), pcas(a, 7)]);
    // one decrement of two
    assert!(releases.is_empty() && executor.backend.events.is_empty());
    // The release is read when the QMD runs, so a payload written after the schedule counts.
    memory.0.insert(a, chained_qmd(b, 1, 2, 4));
    let one_word = |payload: u32| vec![Release::new(0x6000, &payload.to_le_bytes(), "compute")];
    let next = words(&[pcas(b, 3), pcas(a, 7)]);
    assert_eq!(executor.run(&mut memory, &next).unwrap(), one_word(1));
    memory.0.insert(b, chained_qmd(c, 2, 2, 4));
    let next = words(&[pcas(c, 3), pcas(b, 7)]);
    assert_eq!(executor.run(&mut memory, &next).unwrap(), one_word(2));
    let launched: Vec<u128> = dispatches(&executor)
        .iter()
        .map(|d| d.qmd_address)
        .collect();
    assert_eq!(launched, [a.into(), b.into()]);
}

#[test]
fn test_an_increment_holds_a_scheduled_qmd_until_a_decrement() {
    let a = 0x5000_0000;
    let mut memory = Pages::default();
    memory.0.insert(a, chained_qmd(0x5000_0100, 5, 0, 4));
    let (mut executor, releases) = run_with(&mut memory, &[pcas(a, 0xC), pcas(a, 3)]);
    assert!(releases.is_empty() && executor.backend.events.is_empty());
    assert_eq!(
        executor.run(&mut memory, &pcas(a, 7)).unwrap(),
        [Release::new(0x6000, &5u32.to_le_bytes(), "compute")]
    );
}

#[test]
fn test_a_two_word_release_writes_its_64_bit_payload() {
    let mut words = qmd_words(0x12_3456_7800, [1, 1, 1], [32, 1, 1], 0, 16, &[]);
    words[24..28].copy_from_slice(&[
        0x6000,
        1 << 23 | 1 << 29 | 2 << 30,
        0x89AB_CDEF,
        0x0123_4567,
    ]);
    let (_, releases) = run(&[write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA, &words)]);
    assert_eq!(
        releases,
        [Release::new(
            0x6000,
            &0x0123_4567_89AB_CDEFu64.to_le_bytes(),
            "compute"
        )]
    );
}

#[test]
fn test_qmds_that_schedule_each_other_in_a_ring_stop_at_the_launch_limit() {
    let (a, b) = (0x5000_0000, 0x5000_0100);
    let mut memory = Pages::default();
    memory.0.insert(a, chained_qmd(b, 1, 0, 1));
    memory.0.insert(b, chained_qmd(a, 2, 0, 1));
    let (executor, releases) = run_with(&mut memory, &[pcas(a, 3)]);
    assert_eq!(executor.backend.events.len(), gpu::QMD_LAUNCH_LIMIT);
    assert_eq!(releases.len(), gpu::QMD_LAUNCH_LIMIT);
    let limit = format!("QMDs launched each other {} times", gpu::QMD_LAUNCH_LIMIT);
    assert!(executor.notes.join("; ").contains(&limit));
}

#[test]
fn test_loading_the_last_inline_qmd_word_launches_it() {
    let words = qmd_words(
        0x12_3456_7800,
        [8, 4, 2],
        [16, 2, 1],
        0x400,
        32,
        &[(0, (0x10_0000_0100, 0x30)), (3, (0x11_0000, 0x1000))],
    );
    let (mut executor, _) = run(&[
        write(COMPUTE, gpu::SET_INLINE_QMD_ADDRESS_A, &[0x1]),
        write(COMPUTE, gpu::SET_INLINE_QMD_ADDRESS_B, &[0x1063_D0D0]),
        write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA, &words[..40]),
        write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA + 4 * 40, &words[40..]),
    ]);
    let events = dispatches(&executor);
    assert_eq!(events.len(), 1);
    let event = events[0];
    assert!(event.inline);
    assert_eq!(event.qmd_address, 0x110_63D0_D000);
    assert_eq!(event.qmd, words);
    let want = Qmd {
        program: 0x12_3456_7800,
        grid: (8, 4, 2),
        block: (16, 2, 1),
        shared_size: 0x400,
        registers: 32,
        cbufs: BTreeMap::from([(0, (0x10_0000_0100, 0x30)), (3, (0x11_0000, 0x1000))]),
    };
    assert_eq!(Qmd::parse(&event.qmd), want);
    assert_eq!(executor.stats(), "gpu: 0 clears, 0 draws, 1 dispatches");
}

#[test]
fn an_inline_qmd_address_keeps_the_high_bits_of_its_registers() {
    let words = qmd_words(0x12_3456_7800, [1, 1, 1], [32, 1, 1], 0, 16, &[]);
    let (executor, _) = run(&[
        write(
            COMPUTE,
            gpu::SET_INLINE_QMD_ADDRESS_A,
            &[0x7D0F_5AA7, 0xCC4],
        ),
        write(COMPUTE, gpu::LOAD_INLINE_QMD_DATA, &words),
    ]);
    assert_eq!(
        dispatches(&executor)[0].qmd_address,
        0x7D_0F5A_A700_000C_C400
    );
}

#[test]
fn a_macro_reads_registers_past_the_register_file_as_zero() {
    // STATE names word 0x4364, byte method 0x10D90: past the register file, not 0xD90.
    let macro_ = program(
        &[
            one(alu(mme::STATE, 1, ZERO, IMM, 0x4364)),
            inst(
                alu(mme::ADD, ZERO, 1, ZERO, 0),
                put(emit_method(0x1A08, 0)),
                out(OUT_IMM1, OUT_ALU0),
                O0,
            ),
        ],
        true,
    );
    let (mut executor, _) = run(&[
        upload(5, &macro_, 0),
        write(THREE_D, 0xD90, &[100]),
        write(THREE_D, 0x1A08, &[7]),
        call(5, &[0]),
    ]);
    assert_eq!(executor.engine(gpu::THREE_D).state(0x1A08), 0);
    // nor does an address between registers read the one before it
    let engine = executor.engine(gpu::THREE_D);
    assert_eq!((engine.state(0xD90), engine.state(0xD91)), (100, 0));
    assert!(!engine.regs().contains(0xD91));
}

#[test]
fn constant_loads_past_the_last_offset_are_refused_until_the_offset_is_written() {
    let mut written = Written::default();
    let select = write(
        THREE_D,
        gpu::SET_CONSTANT_BUFFER_SELECTOR_A,
        &[0x100, 1, 0x200],
    );
    let load = |values: &[u32]| {
        let mut words = vec![header(
            NON_INCREASING,
            THREE_D,
            gpu::LOAD_CONSTANT_BUFFER,
            values.len() as u32,
        )];
        words.extend_from_slice(values);
        words
    };
    let (mut executor, _) = run_with(
        &mut written,
        &[
            select,
            write(THREE_D, gpu::LOAD_CONSTANT_BUFFER_OFFSET, &[0xFFFF_FFFC]),
            load(&[0xAAAA_AAAA, 0xBBBB_BBBB]),
        ],
    );
    // the offset runs on past 2**32, as the reference's does, instead of back to the start
    assert!(written.0.is_empty(), "{:x?}", written.0);
    let again = [
        write(THREE_D, gpu::LOAD_CONSTANT_BUFFER_OFFSET, &[8]),
        load(&[0xCCCC_CCCC]),
    ]
    .concat();
    executor.run(&mut written, &again).unwrap();
    assert_eq!(
        written.0,
        BTreeMap::from([(0x1_0000_0208, 0xCCCC_CCCCu32.to_le_bytes().to_vec())])
    );
}

#[test]
fn test_unknown_methods_are_logged_once() {
    let (mut executor, _) = run(&[
        write(THREE_D, 0x3000, &[1]),
        write(THREE_D, 0x3000, &[2]),
        write(COMPUTE, 0x3004, &[3]),
    ]);
    assert_eq!(
        executor.stats(),
        "gpu: 0 clears, 0 draws, 0 dispatches, new unknown methods 0xc797:0x3000 0xc7c0:0x3004"
    );
    assert_eq!(executor.unknown[&(gpu::THREE_D, 0x3000)], 2);
    executor
        .run(&mut Pages::default(), &write(THREE_D, 0x3000, &[3]))
        .unwrap();
    assert_eq!(executor.stats(), "gpu: 0 clears, 0 draws, 0 dispatches");
}

/// A macro that stores its second parameter at the data RAM word its first names.
fn store_macro() -> Vec<u32> {
    program(&[one(alu(mme::DWRITE, ZERO, LOAD0, LOAD1, 0))], true)
}

#[test]
fn channels_of_a_group_share_macro_code_and_keep_data_of_their_own() {
    let mut graphics = Executor::default();
    graphics
        .run(
            &mut Pages::default(),
            &[bind(), upload(3, &store_macro(), 40)].concat(),
        )
        .unwrap();
    // A second channel of the group calls the macro from its compute class.
    let mut compute = Executor::default();
    compute.use_macros(graphics.ram.sharing_code());
    assert!(compute.ram.shares_code_with(&graphics.ram));
    let store = |value| {
        let slot = mme::CALL_MACRO + 8 * 3;
        [
            write(COMPUTE, slot, &[10]),
            write(COMPUTE, slot + 4, &[value]),
        ]
        .concat()
    };
    compute
        .run(&mut Pages::default(), &[bind(), store(0x77)].concat())
        .unwrap();
    assert_eq!((compute.ram.dram[10], graphics.ram.dram[10]), (0x77, 0));
    // A macro uploaded through either channel is the other's too.
    compute
        .run(&mut Pages::default(), &upload(4, &store_macro(), 80))
        .unwrap();
    assert_eq!(
        (graphics.ram.starts()[4], compute.ram.starts()[4]),
        (80, 80)
    );
    // A channel that leaves the group keeps its data RAM, and runs macros of its own.
    compute.use_macros(MacroRam::new());
    assert!(!compute.ram.shares_code_with(&graphics.ram));
    assert_eq!(compute.ram.dram[10], 0x77);
    assert_eq!((compute.ram.starts()[4], graphics.ram.starts()[4]), (0, 80));
}
