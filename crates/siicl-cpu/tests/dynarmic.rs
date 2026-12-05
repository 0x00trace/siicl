//! Tests of siicl-cpu on small AArch64 programs that the tests assemble themselves, ported from
//! tests/test_dynarmic.py.

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::assemble;
use siicl_cpu::{Access, Core, EXECUTE, Error, FaultKind, Machine, READ, Reason, Stop, WRITE};

const CODE: u64 = 0x10000;
const DATA: u64 = 0x20000;
const STACK: u64 = 0x30000;

fn machine() -> Machine {
    Machine::new(2, 39).expect("make a machine")
}

fn load(m: &mut Machine, source: &str, data: &[u8]) -> Core {
    m.map(CODE, 0x10000, READ | EXECUTE).unwrap();
    m.map(DATA, 0x1000, READ | WRITE).unwrap();
    m.map(STACK, 0x10000, READ | WRITE).unwrap();
    m.write(CODE, &assemble(source)).unwrap();
    m.write(DATA, data).unwrap();
    let mut c = m.core(true).unwrap();
    c.set_pc(CODE);
    c.set_sp(STACK + 0x10000);
    c
}

fn run(c: &mut Core, m: &Machine) -> Stop {
    c.run(m, None).expect("run")
}

fn fault(address: u64, access: Access, kind: FaultKind) -> Reason {
    Reason::Fault {
        address,
        access,
        kind,
    }
}

#[test]
fn test_stops_at_each_svc_and_resumes_after_it() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        "mov x0, #7\nsvc #0x21\nadd x0, x0, #1\nsvc #0x80",
        &[],
    );
    let first = run(&mut c, &m);
    assert_eq!(
        (first.reason, first.pc, c.pc(), c.x(0)),
        (Reason::Svc(0x21), CODE + 4, CODE + 8, 7)
    );
    c.set_x(0, 40);
    let second = run(&mut c, &m);
    assert_eq!(
        (second.reason, second.pc, c.x(0)),
        (Reason::Svc(0x80), CODE + 12, 41)
    );
}

#[test]
fn test_reports_a_bad_access_at_the_instruction_that_made_it() {
    let cases = [
        (
            "mov x1, #0x50000\nldr x0, [x1]".to_string(),
            Access::Read,
            FaultKind::Unmapped,
            0x50000,
        ),
        (
            "mov x1, #0x50000\nstr x0, [x1, #8]".to_string(),
            Access::Write,
            FaultKind::Unmapped,
            0x50008,
        ),
        (
            format!("mov x1, #{CODE:#x}\nstr x0, [x1]"),
            Access::Write,
            FaultKind::Protected,
            CODE,
        ),
    ];
    for (source, access, kind, address) in cases {
        let mut m = machine();
        let mut c = load(&mut m, &format!("{source}\nsvc #0"), &[]);
        c.set_x(0, 0x55);
        let stop = run(&mut c, &m);
        assert_eq!(
            (stop.reason, stop.pc),
            (fault(address, access, kind), CODE + 4),
            "{source}"
        );
        assert_eq!((c.pc(), c.x(0)), (CODE + 4, 0x55));
    }
}

#[test]
fn test_reports_a_jump_to_unmapped_memory_as_a_fetch_fault() {
    let mut m = machine();
    let mut c = load(&mut m, "mov x1, #0x50000\nblr x1", &[]);
    let stop = run(&mut c, &m);
    let reason = fault(0x50000, Access::Fetch, FaultKind::Unmapped);
    assert_eq!((stop.reason, stop.pc, c.x(30)), (reason, 0x50000, CODE + 8));
}

#[test]
fn test_reports_undefined_instructions_and_breakpoints_at_the_instruction() {
    let mut m = machine();
    let mut c = load(&mut m, "nop\nudf #0\nbrk #0x7d0", &[]);
    assert_eq!(
        (run(&mut c, &m).reason, c.pc()),
        (Reason::Undefined, CODE + 4)
    );
    c.set_pc(CODE + 8);
    let stop = run(&mut c, &m);
    assert_eq!(
        (stop.reason, stop.pc, c.pc()),
        (Reason::Break(0x7D0), CODE + 8, CODE + 8)
    );
}

#[test]
fn test_hints_do_nothing() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        "yield\nwfe\nsevl\npacibsp\nautibsp\nxpaclri\nmov x0, #3\nsvc #0",
        &[],
    );
    assert_eq!((run(&mut c, &m).reason, c.x(0)), (Reason::Svc(0), 3));
}

#[test]
fn test_instruction_budget_stops_a_loop_and_the_loop_can_continue() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        "mov x0, #0\n1: add x0, x0, #1\ncmp x0, #1000\nb.ne 1b\nsvc #1",
        &[],
    );
    let stop = c.run(&m, Some(100)).unwrap();
    // dynarmic checks the budget between blocks, so a run ends at the end of the loop's block.
    assert_eq!(stop.reason, Reason::Limit);
    assert!(
        (100..103).contains(&c.ticks()) && 0 < c.x(0) && c.x(0) < 1000,
        "{} {}",
        c.ticks(),
        c.x(0)
    );
    let stop = loop {
        let stop = c.run(&m, Some(100)).unwrap();
        if stop.reason != Reason::Limit {
            break stop;
        }
    };
    assert_eq!((stop.reason, c.x(0)), (Reason::Svc(1), 1000));
    assert_eq!(c.run(&m, Some(0)), Err(Error::ZeroLimit));
}

#[test]
fn test_a_run_goes_on_to_the_end_of_its_block() {
    let mut m = machine();
    let source = format!("mov x0, #0\n{}svc #1", "add x0, x0, #1\n".repeat(60));
    let mut c = load(&mut m, &source, &[]);
    let stop = c.run(&m, Some(10)).unwrap();
    assert_eq!((stop.reason, c.ticks(), c.x(0)), (Reason::Svc(1), 62, 60));
}

#[test]
fn test_runs_are_repeatable() {
    let source = "mov x0, #0\n1: add x0, x0, #1\ntst x0, #7\nb.ne 2f\nadd x1, x1, #1\n2: cmp x0, #900\nb.ne 1b\nsvc #1";
    let trace = || {
        let mut m = Machine::new(1, 39).unwrap();
        let mut c = load(&mut m, source, &[]);
        let mut seen = Vec::new();
        for _ in 0..20 {
            for limit in [5, 17, 1, 40, 3] {
                let stop = c.run(&m, Some(limit)).unwrap();
                seen.push((stop.reason, c.ticks(), c.pc(), c.x(0), c.x(1)));
            }
        }
        seen
    };
    assert_eq!(trace(), trace());
}

#[test]
fn test_accesses_across_a_page_boundary_reach_both_host_pages() {
    let source = format!(
        "
        mov x1, #{DATA:#x}
        add x1, x1, #0xFFC
        ldr x0, [x1]
        mov x2, #0x7788
        movk x2, #0x5566, lsl #16
        str x2, [x1]
        svc #0
    "
    );
    let mut m = machine();
    let mut c = load(&mut m, &source, &[]);
    m.map(DATA + 0x1000, 0x1000, READ | WRITE).unwrap(); // a separate host allocation
    m.write(DATA + 0xFF8, &(0..16).collect::<Vec<u8>>())
        .unwrap();
    assert_eq!(run(&mut c, &m).reason, Reason::Svc(0));
    assert_eq!(c.x(0), u64::from_le_bytes([4, 5, 6, 7, 8, 9, 10, 11]));
    assert_eq!(
        m.read(DATA + 0xFFC, 8).unwrap(),
        0x5566_7788u64.to_le_bytes()
    );
}

/// Run two cores of \`m\` from CODE at the same time, on two host threads, until each stops.
fn run_on_two_cores(m: &Machine, first: &mut Core, second: &mut Core) {
    let stops = std::thread::scope(|s| {
        let a = s.spawn(|| first.run(m, None).unwrap());
        let b = s.spawn(|| second.run(m, None).unwrap());
        [a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(stops.map(|s| s.reason), [Reason::Svc(0), Reason::Svc(0)]);
}

#[test]
fn test_exclusive_increments_on_two_cores_in_parallel_lose_no_updates() {
    let n = 200_000;
    let source = format!(
        "
        mov x1, #{DATA:#x}
    1:  ldxr x2, [x1]
        add x2, x2, #1
        stxr w4, x2, [x1]
        cbnz w4, 1b
        subs x3, x3, #1
        b.ne 1b
        svc #0
    "
    );
    let mut m = machine();
    let mut first = load(&mut m, &source, &[]);
    let mut second = m.core(true).unwrap();
    for c in [&mut first, &mut second] {
        c.set_pc(CODE);
        c.set_x(3, n);
    }
    run_on_two_cores(&m, &mut first, &mut second);
    assert_eq!(m.read_u64(DATA).unwrap(), 2 * n);
}

#[test]
fn test_counter_reads_return_the_counter_and_advance_it() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        "mrs x0, cntpct_el0\nmrs x1, cntvct_el0\nmrs x2, cntfrq_el0\nsvc #0",
        &[],
    );
    c.set_counter(1000);
    assert_eq!(run(&mut c, &m).reason, Reason::Svc(0));
    assert_eq!(
        (c.x(0), c.x(1), c.x(2), c.counter()),
        (1000, 1001, 19_200_000, 1002)
    );
}

#[test]
fn test_thread_registers() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        "mrs x0, tpidrro_el0\nmrs x1, tpidr_el0\nmsr tpidr_el0, x2\nsvc #0",
        &[],
    );
    c.set_tpidrro_el0(0x1111);
    c.set_tpidr_el0(0x2222);
    c.set_x(2, 0x3333);
    run(&mut c, &m);
    assert_eq!((c.x(0), c.x(1), c.tpidr_el0()), (0x1111, 0x2222, 0x3333));
}

#[test]
fn test_runs_the_architecture_features_it_decodes() {
    let source = format!(
        "
        mov x1, #{DATA:#x}
        ldr q1, [x1, #16]
        ldr q2, [x1, #32]
        movi v0.4s, #0
        udot v0.4s, v1.16b, v2.16b // FEAT_DotProd
        mov w7, v0.s[0]
        ldr h3, [x1, #48]
        fneg h4, h3                // FEAT_FP16, the one instruction of it that games use
        umov w8, v4.h[0]
        ldr x9, [x1, #56]
        mov w10, #-1
        crc32x w10, w10, x9        // FEAT_CRC32
        mvn w10, w10
        svc #0
    "
    );
    let half_1_5: u16 = 0x3E00; // 1.5 as a half-precision float
    let mut data = vec![0u8; 16];
    data.extend(1..=16u8);
    data.extend([2u8; 16]);
    data.extend(half_1_5.to_le_bytes());
    data.extend([0u8; 6]);
    data.extend(0x0123_4567_89AB_CDEFu64.to_le_bytes());
    let mut m = machine();
    let mut c = load(&mut m, &source, &data);
    assert_eq!(run(&mut c, &m).reason, Reason::Svc(0));
    assert_eq!(c.x(7), 2 * (1 + 2 + 3 + 4));
    assert_eq!(c.x(8), 0xBE00); // -1.5
    assert_eq!(
        c.x(10),
        u64::from(crc32fast::hash(&0x0123_4567_89AB_CDEFu64.to_le_bytes()))
    );
}

/// docs/cpu-backend.md lists these; this test records which ones are missing.
#[test]
fn test_instructions_dynarmic_does_not_run() {
    let instructions = [
        "fadd h4, h3, h3", // FEAT_FP16 arithmetic; games use only FNEG of it
        "fmul v0.8h, v1.8h, v2.8h",
        "mrs x0, pmcr_el0", // performance monitor registers
        "msr pmcntenset_el0, x0",
        "stg x1, [x1]", // FEAT_MTE
    ];
    for instruction in instructions {
        let mut m = machine();
        let mut c = load(
            &mut m,
            &format!("mov x1, #{DATA:#x}\n{instruction}\nsvc #0"),
            &[],
        );
        assert_eq!(
            (run(&mut c, &m).reason, c.pc()),
            (Reason::Undefined, CODE + 4),
            "{instruction}"
        );
    }
}

#[test]
fn test_generic_authentication_codes_depend_on_both_inputs() {
    let source = "pacga x3, x0, x1\npacga x4, x0, x1\npacga x5, x0, x2\npacga x6, x2, x1\npacga x7, x0, sp\nsvc #0";
    let mut m = machine();
    let mut c = load(&mut m, source, &[]);
    for (i, value) in [
        0x1111_2222_3333_4444,
        0x5555_6666_7777_8888,
        0x5555_6666_7777_8889,
    ]
    .into_iter()
    .enumerate()
    {
        c.set_x(i as u32, value);
    }
    assert_eq!(run(&mut c, &m).reason, Reason::Svc(0));
    let codes: Vec<u64> = (3..8).map(|i| c.x(i)).collect();
    let mut distinct = codes[1..].to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(codes[0] == codes[1] && distinct.len() == 4, "{codes:x?}");
    assert!(
        codes
            .iter()
            .all(|&code| code & 0xFFFF_FFFF == 0 && code >> 32 != 0),
        "{codes:x?}"
    );
}

const ATOMIC_COUNTERS: [(&str, &str); 3] = [
    (
        "ldaddal",
        "
        mov x2, #1
    1:  ldaddal x2, x4, [x1]
        subs x3, x3, #1
        b.ne 1b
        svc #0
    ",
    ),
    (
        "casal",
        "
    1:  ldr x4, [x1]
    2:  mov x5, x4
        add x6, x4, #1
        casal x4, x6, [x1]         // x4 becomes the value that was in memory
        cmp x4, x5
        b.ne 2b
        subs x3, x3, #1
        b.ne 1b
        svc #0
    ",
    ),
    (
        "swpal lock",
        "
        mov w2, #1
    1:  mov w4, w2
        swpal w4, w4, [x1, #0]     // take the lock at [x1]: the old value is 0 when it was free
        cbnz w4, 1b
        ldr x5, [x1, #8]           // the counter, protected by the lock
        add x5, x5, #1
        str x5, [x1, #8]
        stlr wzr, [x1]
        subs x3, x3, #1
        b.ne 1b
        svc #0
    ",
    ),
];

#[test]
fn test_atomic_instructions_on_two_cores_in_parallel_lose_no_updates() {
    let n = 200_000;
    for (name, source) in ATOMIC_COUNTERS {
        let mut m = machine();
        let mut first = load(&mut m, source, &[]);
        let mut second = m.core(true).unwrap();
        for c in [&mut first, &mut second] {
            c.set_pc(CODE);
            c.set_x(1, DATA);
            c.set_x(3, n);
        }
        run_on_two_cores(&m, &mut first, &mut second);
        let counter = DATA + if name.contains("lock") { 8 } else { 0 };
        assert_eq!(m.read_u64(counter).unwrap(), 2 * n, "{name}");
    }
}

#[test]
fn test_a_fault_in_an_atomic_instruction_stops_the_run() {
    let cases = [
        (
            "ldaddal x2, x4, [x1]",
            0x50000,
            None,
            Access::Read,
            FaultKind::Unmapped,
        ),
        (
            "casal x2, x4, [x1]",
            0x50000,
            None,
            Access::Read,
            FaultKind::Unmapped,
        ),
        (
            "swpal w2, w4, [x1]",
            DATA,
            Some(READ),
            Access::Write,
            FaultKind::Protected,
        ),
        (
            "casal x2, x4, [x1]",
            DATA,
            Some(READ),
            Access::Write,
            FaultKind::Protected,
        ),
        (
            "casp x2, x3, x4, x5, [x1]",
            DATA,
            Some(READ),
            Access::Write,
            FaultKind::Protected,
        ),
    ];
    for (instruction, address, perm, access, kind) in cases {
        let mut m = machine();
        let mut c = load(&mut m, &format!("nop\n{instruction}\nsvc #0"), &[]);
        if let Some(perm) = perm {
            m.protect(DATA, 0x1000, perm).unwrap();
        }
        let before = [0x11, address, 0x22, 0x33, 0x44, 0x55];
        for (i, value) in before.into_iter().enumerate() {
            c.set_x(i as u32, value);
        }
        let stop = c.run(&m, Some(1000)).unwrap();
        assert_eq!(
            (stop.reason, stop.pc),
            (fault(address, access, kind), CODE + 4),
            "{instruction}"
        );
        assert_eq!(
            (0..6).map(|i| c.x(i)).collect::<Vec<_>>(),
            before,
            "{instruction}"
        );
    }
}

#[test]
fn test_an_instruction_budget_ends_a_loop_of_atomic_instructions() {
    let source = format!(
        "mov x1, #{DATA:#x}\nmov x2, #1\n1: ldadd x2, x4, [x1]\ncmp x4, #999\nb.ne 1b\nsvc #1"
    );
    let mut m = machine();
    let mut c = load(&mut m, &source, &[]);
    let mut stops = 0;
    let stop = loop {
        let stop = c.run(&m, Some(50)).unwrap();
        if stop.reason != Reason::Limit {
            break stop;
        }
        stops += 1;
    };
    assert_eq!(
        (stop.reason, m.read_u64(DATA).unwrap()),
        (Reason::Svc(1), 1000)
    );
    assert!(stops > 10, "{stops}");
}

#[test]
fn test_reads_and_writes_guest_memory_and_registers() {
    let mut m = machine();
    let mut c = load(&mut m, "svc #0", &[]);
    m.write(DATA + 8, &0xFEDC_BA98_7654_3210u64.to_le_bytes())
        .unwrap();
    assert_eq!(m.read(DATA + 8, 4).unwrap(), [0x10, 0x32, 0x54, 0x76]);
    assert_eq!(
        (
            m.read_u32(DATA + 12).unwrap(),
            m.read_u64(DATA + 8).unwrap()
        ),
        (0xFEDC_BA98, 0xFEDC_BA98_7654_3210)
    );
    c.set_v(5, 1 << 127 | 0x1234);
    assert_eq!(c.v(5), 1 << 127 | 0x1234);
    assert_eq!(
        m.read(0x50000, 4),
        Err(Error::GuestMemory {
            write: false,
            address: 0x50000,
            size: 4
        })
    );
    let err = m.map(0x60010, 0x1000, READ).unwrap_err();
    assert!(err.to_string().contains("pages"), "{err}");
}

#[test]
fn test_saved_contexts_switch_one_core_between_threads() {
    let mut m = machine();
    let mut c = load(&mut m, "add x0, x0, #1\nfmov d0, x0\nsvc #0\nb .-12", &[]);
    c.set_x(0, 100);
    c.set_tpidrro_el0(0xAAAA);
    let a = c.save_context();
    c.set_x(0, 200);
    c.set_tpidrro_el0(0xBBBB);
    let b = c.save_context();
    let mut contexts = [a, b];
    for (i, want) in [(0, 101), (1, 201), (0, 101)] {
        c.restore_context(&contexts[i]);
        assert_eq!(run(&mut c, &m).reason, Reason::Svc(0));
        assert_eq!((c.x(0), c.v(0)), (want, u128::from(want)));
        contexts[i].x[0] = want - 1; // the next turn of this thread starts from the same value
    }
    c.restore_context(&contexts[1]);
    assert_eq!(c.tpidrro_el0(), 0xBBBB);
}

#[test]
fn test_rewritten_code_runs_after_a_write() {
    let mut m = machine();
    let mut c = load(&mut m, "mov x0, #1\nsvc #0", &[]);
    assert_eq!((run(&mut c, &m).reason, c.x(0)), (Reason::Svc(0), 1));
    m.write(CODE, &assemble("mov x0, #2")).unwrap();
    c.set_pc(CODE);
    assert_eq!((run(&mut c, &m).reason, c.x(0)), (Reason::Svc(0), 2));
}

#[test]
fn test_protect_and_unmap_change_what_code_can_do() {
    let mut m = machine();
    let mut c = load(
        &mut m,
        &format!("mov x1, #{DATA:#x}\nstr x0, [x1]\nsvc #0"),
        &[],
    );
    m.protect(DATA, 0x1000, READ).unwrap();
    assert!(matches!(
        run(&mut c, &m).reason,
        Reason::Fault {
            kind: FaultKind::Protected,
            ..
        }
    ));
    c.set_pc(CODE);
    m.unmap(DATA, 0x1000).unwrap();
    assert!(matches!(
        run(&mut c, &m).reason,
        Reason::Fault {
            kind: FaultKind::Unmapped,
            ..
        }
    ));
    c.set_pc(CODE);
    m.protect(CODE, 0x10000, READ).unwrap();
    let stop = run(&mut c, &m);
    assert!(
        matches!(
            stop.reason,
            Reason::Fault {
                access: Access::Fetch,
                kind: FaultKind::Protected,
                ..
            }
        ),
        "{stop:?}"
    );
}

#[test]
fn test_halt_stops_a_run_from_another_thread() {
    let mut m = Machine::new(1, 39).unwrap();
    m.map(CODE, 0x1000, READ | EXECUTE).unwrap();
    m.write(CODE, &assemble("1: b 1b")).unwrap();
    let mut c = m.core(false).unwrap();
    c.set_pc(CODE);
    assert_eq!(c.run(&m, Some(10)), Err(Error::Uncounted));
    halt_and_check(&mut c, &m);
}

fn halt_and_check(c: &mut Core, m: &Machine) {
    let halter = c.halter();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        halter.halt();
    });
    let start = Instant::now();
    let stop = run(c, m);
    timer.join().unwrap();
    assert!(
        stop.reason == Reason::Halted && start.elapsed() < Duration::from_secs(5),
        "{stop:?}"
    );
}

/// A core whose code buffer can't be reserved is an error, not an abort: the C library catches the
/// C++ exception that dynarmic throws. The test runs itself again with prlimit limiting its address
/// space, which leaves room for a small machine but not for the core's code buffer.
#[cfg(target_os = "linux")]
#[test]
fn a_core_that_cannot_be_made_is_an_error() {
    const NAME: &str = "a_core_that_cannot_be_made_is_an_error";
    if std::env::var_os("SIICL_CPU_LOW_MEMORY").is_some() {
        let mut m = Machine::new(1, 32).expect("make a machine");
        match m.core(true) {
            Err(Error::Core(0)) => println!("core refused"),
            Ok(_) => println!("core made"),
            Err(err) => panic!("{err}"),
        }
        return;
    }
    let exe = std::env::current_exe().expect("the test executable");
    let Ok(out) = Command::new("prlimit")
        .arg(format!("--as={}", 96 << 20))
        .arg(&exe)
        .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
        .env("SIICL_CPU_LOW_MEMORY", "1")
        .output()
    else {
        eprintln!("skipped: prlimit (util-linux) is not installed");
        return;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("core refused"),
        "{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
