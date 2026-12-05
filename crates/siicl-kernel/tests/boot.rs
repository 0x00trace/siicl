//! Tests for starting a process and writing the boot log, on synthetic modules (a port of the
//! setup tests of tests/test_boot.py). The expected log text is what the Python reference wrote
//! for the same modules.

use std::collections::BTreeMap;

use siicl_cpu::testkit::assemble;
use siicl_cpu::{Reason, Stop};
use siicl_dump::npdm;
use siicl_dump::testkit::{NpdmSpec, NsoSpec};
use siicl_kernel::addrspace::{LAYOUT_39BIT, MemoryState};
use siicl_kernel::bootlog::{BootLog, write_setup};
use siicl_kernel::kernel::{self, Kernel, TLS_SIZE, TLS_THREAD_HANDLE};
use siicl_kernel::objects::{HandleTable, Object, ThreadId};

const BASE: u64 = LAYOUT_39BIT.code.start;
const LAYOUT: siicl_kernel::addrspace::Layout = LAYOUT_39BIT;

const START: &str = "
    mov x2, x0
    mov x3, x1
    mrs x4, tpidrro_el0
    mov x5, sp
    adr x6, .
    svc #0x01
";

fn all_svcs() -> Vec<u32> {
    (1..0x81).collect()
}

fn npdm_for_tests() -> npdm::Npdm {
    let svcs = all_svcs();
    npdm::parse(
        &NpdmSpec {
            svcs: &svcs,
            ..NpdmSpec::default()
        }
        .build(),
    )
    .unwrap()
}

fn nso(text: &[u8], rodata: &[u8], data: &[u8], bss: u32) -> Vec<u8> {
    NsoSpec {
        rodata,
        data,
        bss,
        ..NsoSpec::new(text)
    }
    .build()
}

fn process(rtld_source: &str, extra: Vec<(&str, Vec<u8>)>) -> Kernel {
    let mut mods = BTreeMap::from([(
        "rtld".to_string(),
        nso(&assemble(rtld_source), b"ro", b"data", 0),
    )]);
    mods.extend(extra.into_iter().map(|(name, raw)| (name.to_string(), raw)));
    Kernel::new(&mods, Some(npdm_for_tests()), LAYOUT_39BIT).unwrap()
}

#[test]
fn test_main_thread_starts_at_rtld_with_the_registers_the_system_gives_it() {
    let mut p = process(START, vec![("main", nso(&[0; 4], b"ro", b"data", 0x1000))]);
    let stop: Stop = p.core.run(p.space.machine(), None).unwrap();
    let t = p.threads[p.main_thread.0].clone();
    assert_eq!(
        (stop.reason, p.describe_address(stop.pc).as_str()),
        (Reason::Svc(0x01), "rtld+0x14")
    );
    assert_eq!(
        (p.core.x(2), p.core.x(3), p.core.x(6)),
        (0, u64::from(t.handle), BASE + 0x10)
    );
    assert_eq!(t.handle, 0x8000);
    assert_eq!(p.handles.get(t.handle), Some(Object::Thread(p.main_thread)));
    assert!(p.core.x(4) == t.tls && LAYOUT.kernel_map.contains(t.tls, TLS_SIZE));
    let stack = p.space.query(t.stack_top - 1);
    assert!(p.core.x(5) == t.stack_top && t.stack_top == stack.end());
    assert_eq!((stack.size, stack.state), (0x100000, MemoryState::Stack));
    assert!(LAYOUT.stack.contains(stack.start, 1));
    assert_eq!((t.priority, t.core), (44, 0));
    assert_eq!(p.space.query(t.tls).state, MemoryState::ThreadLocal);
    // Zero but for the thread's handle, where the SDK's GetCurrentThread finds it.
    let mut expected = vec![0u8; TLS_SIZE as usize];
    expected[TLS_THREAD_HANDLE as usize..][..4].copy_from_slice(&t.handle.to_le_bytes());
    assert_eq!(p.space.read(t.tls, TLS_SIZE as usize).unwrap(), expected);
}

#[test]
fn test_refuses_a_process_without_a_39_bit_address_space() {
    let mut raw = NpdmSpec::default().build();
    raw[0x0C] = 0x33; // 64-bit, 36-bit address space
    let mods = BTreeMap::from([("rtld".to_string(), nso(&[0; 4], b"ro", b"data", 0x1000))]);
    let err = Kernel::new(&mods, Some(npdm::parse(&raw).unwrap()), LAYOUT_39BIT)
        .err()
        .unwrap();
    assert!(err.to_string().contains("36-bit"), "{err}");
    assert!(
        err.to_string()
            .starts_with("siicl runs only 64-bit processes with a 39-bit address space, not ")
    );
}

#[test]
fn test_handles_carry_a_serial_number_above_the_slot_index() {
    let mut table = HandleTable::new(4);
    let a = table.add(Object::Thread(ThreadId(0))).unwrap();
    let b = table.add(Object::Thread(ThreadId(1))).unwrap();
    assert_eq!((a, b), (0x8000, 0x10001));
    assert_eq!(
        table.get(0x18000),
        None,
        "slot 0 with the wrong serial number"
    );
}

#[test]
fn closed_handles_free_their_slot_for_the_next_handle_with_the_next_serial_number() {
    // The values the reference's HandleTable gives for the same adds and closes.
    let obj = |n| Object::Thread(ThreadId(n));
    let mut table = HandleTable::default();
    let a = table.add(obj(0)).unwrap();
    let b = table.add(obj(1)).unwrap();
    let c = table.add(obj(2)).unwrap();
    assert_eq!((a, b, c), (32768, 65537, 98306));
    assert!(table.close(b));
    let d = table.add(obj(3)).unwrap();
    assert_eq!(d, 131073);
    assert!(table.close(a) && table.close(d));
    assert!(!table.close(d), "closed already");
    let added: Vec<u32> = (4..7).map(|n| table.add(obj(n)).unwrap()).collect();
    assert_eq!(added, [163840, 196609, 229379]);
    let objects: Vec<Object> = table.objects().collect();
    assert_eq!(
        objects,
        [obj(2), obj(4), obj(5), obj(6)],
        "in the order the handles were made"
    );
    assert_eq!(table.get(b), None, "slot 1 has a new serial number");

    // The serial number counts to 0x7FFF and starts again at 1.
    let mut small = HandleTable::new(2);
    assert_eq!(small.add(obj(0)).unwrap(), 0x8000);
    let mut seen = Vec::new();
    for i in 0..0x7FFF + 3 {
        let h = small.add(obj(1)).unwrap();
        if !(2..=0x7FFF - 2).contains(&i) {
            seen.push(h);
        }
        small.close(h);
    }
    assert_eq!(seen, [0x10001, 0x18001, 0x8001, 0x10001, 0x18001, 0x20001]);
    small.add(obj(2)).unwrap();
    assert_eq!(small.add(obj(3)).unwrap_err().0, "the handle table is full");
}

#[test]
fn boot_log_setup_says_where_the_modules_memory_and_main_thread_are() {
    let mods = BTreeMap::from([
        (
            "sdk".to_string(),
            NsoSpec {
                module_id: std::array::from_fn(|i| i as u8),
                ..NsoSpec {
                    rodata: b"r",
                    data: b"d",
                    bss: 0x2000,
                    ..NsoSpec::new(&[1; 0x10])
                }
            }
            .build(),
        ),
        (
            "main".to_string(),
            nso(&[2; 0x1800], &[b'r'; 0x1001], b"main data", 0x10),
        ),
        ("rtld".to_string(), nso(&[3; 4], b"ro", b"data", 0)),
        (
            "subsdk0".to_string(),
            NsoSpec {
                module_id: [0xab; 32],
                ..NsoSpec {
                    rodata: b"",
                    data: b"",
                    bss: 0,
                    ..NsoSpec::new(&[4; 0x2000])
                }
            }
            .build(),
        ),
    ]);
    let mut p = Kernel::new(&mods, Some(npdm_for_tests()), LAYOUT_39BIT).unwrap();
    let mut log = Vec::new();
    write_setup(&p, "null", &mut log).unwrap();
    let expected = concat!(
        "modules:\n",
        "  rtld     0x0008000000-0x0008003000  module id 1111111111111111111111111111111111111111111111111111111111111111\n",
        "  main     0x0008003000-0x0008008000  module id 1111111111111111111111111111111111111111111111111111111111111111\n",
        "  subsdk0  0x0008008000-0x000800a000  module id abababababababababababababababababababababababababababababababab\n",
        "  sdk      0x000800a000-0x000800f000  module id 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\n",
        "memory:\n",
        "  0x0008000000-0x0008001000 r-x code         rtld .text\n",
        "  0x0008001000-0x0008002000 r-- code         rtld .rodata\n",
        "  0x0008002000-0x0008003000 rw- code_data    rtld .data\n",
        "  0x0008003000-0x0008005000 r-x code         main .text\n",
        "  0x0008005000-0x0008007000 r-- code         main .rodata\n",
        "  0x0008007000-0x0008008000 rw- code_data    main .data\n",
        "  0x0008008000-0x000800a000 r-x code         subsdk0 .text\n",
        "  0x000800a000-0x000800b000 r-x code         sdk .text\n",
        "  0x000800b000-0x000800c000 r-- code         sdk .rodata\n",
        "  0x000800c000-0x000800f000 rw- code_data    sdk .data\n",
        "  0x3000000000-0x3000100000 rw- stack        main thread stack\n",
        "  0x4000000000-0x4000001000 rw- thread_local thread-local storage\n",
        "main thread: handle 0x8000, entry rtld+0x0, stack top 0x3000100000, thread-local storage 0x4000000000, priority 44, core 0\n",
        "CPU backend: dynarmic\n",
        "GPU backend: null\n",
        "system counter reads: answered by the CPU backend\n",
    );
    assert_eq!(String::from_utf8(log).unwrap(), expected);

    // A second thread, as CreateThread makes it, takes the next thread-local region of the page.
    let entry = p.modules[1].base + 0x40;
    let t = p.new_thread(entry, 7, 0x1234000, 30, 2).unwrap();
    let t = &p.threads[t.0];
    assert_eq!(
        t.describe(),
        "thread 1 (id 0x101, handle 0x10001, priority 30, core 2): created"
    );
    assert_eq!((t.tls, t.handle), (0x4000000200, 0x10001));
    let described: Vec<String> = [t.tls + 8, entry, 0x10, 1 << 40]
        .iter()
        .map(|&a| p.describe_address(a))
        .collect();
    assert_eq!(
        described,
        [
            "thread-local storage+0x208",
            "main+0x40",
            "0x10",
            "0x10000000000"
        ]
    );
}

#[test]
fn boot_log_counts_a_line_that_repeats_instead_of_writing_it_again() {
    let mut lines: Vec<(u64, usize, &str)> = vec![
        (0, 0, "a"),
        (96, 0, "a"),
        (192, 0, "a"),
        (19_200_000, 1, "b"),
        (19_200_001, 1, "b"),
    ];
    lines.extend([(23_000_000, 0, "b"), (23_000_000, 0, "b")]);
    lines.extend((0..1200).map(|i| (30_000_000 + i, 3, "x")));
    lines.extend([
        (123_456_789, 12, "end"),
        (123_456_790, 12, "end"),
        (123_456_790, 12, "end"),
    ]);
    let seconds = |ticks: u64| ticks as f64 / kernel::TICK_HZ as f64;
    let mut log = BootLog::new(Vec::new());
    for (ticks, thread, text) in lines {
        log.trace(seconds(ticks), thread, text);
    }
    let expected = concat!(
        "   0.000000 t0  a\n",
        "   1.000000 t0  (the line above 2 more times)\n",
        "   1.000000 t1  b\n",
        "   1.197917 t1  (the line above 1 more times)\n",
        "   1.197917 t0  b\n",
        "   1.562500 t0  (the line above 1 more times)\n",
        "   1.562500 t3  x\n",
        "   6.430041 t3  (the line above 1,199 more times)\n",
        "   6.430041 t12 end\n",
        // The count of the last line, which the end of the run writes.
        "57266.230613 t12 (the line above 2 more times)\n",
    );
    assert_eq!(
        String::from_utf8(log.finish(seconds(1 << 40)).unwrap()).unwrap(),
        expected
    );
}

#[test]
fn a_main_thread_on_a_core_the_process_does_not_have_is_refused() {
    let mut raw = NpdmSpec::default().build();
    // The META header's main thread core, past the cores the ThreadInfo descriptor allows (0 to 3).
    raw[0x0F] = 5;
    let mods = BTreeMap::from([("rtld".to_string(), nso(&[0; 4], b"ro", b"data", 0x1000))]);
    let err = Kernel::new(&mods, Some(npdm::parse(&raw).unwrap()), LAYOUT_39BIT)
        .err()
        .unwrap();
    assert_eq!(
        err.to_string(),
        "thread 0 is on core 5, which the process does not have"
    );
}
