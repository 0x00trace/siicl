//! Tests of the test assembler (siicl_cpu::testkit): each form it knows gives the words that
//! aarch64-linux-gnu-as gives, where binutils is installed, and its labels resolve as binutils'.

mod common;

use siicl_cpu::testkit::{assemble, try_assemble};

/// One line of each form the assembler knows.
const FORMS: &[&str] = &[
    "nop",
    "yield",
    "wfe",
    "wfi",
    "sev",
    "sevl",
    "xpaclri",
    "paciasp",
    "pacibsp",
    "autiasp",
    "autibsp",
    "isb",
    "dmb ish",
    "dmb ishld",
    "dsb sy",
    "dsb ishst",
    "svc #0",
    "adr x6, .",
    "adr x0, .+8",
    "adr x30, .-4",
    "adr x2, .+0xffffc",
    "svc #0xffff",
    "brk #0x7d0",
    "udf #0",
    "udf #0x1234",
    ".word 0xd503201f",
    ".inst 0x12345678",
    "mrs x0, cntpct_el0",
    "mrs x1, cntvct_el0",
    "mrs x2, cntfrq_el0",
    "mrs x3, tpidr_el0",
    "mrs x4, tpidrro_el0",
    "mrs x5, pmcr_el0",
    "mrs x6, fpcr",
    "mrs x7, fpsr",
    "mrs x8, nzcv",
    "mrs x9, ctr_el0",
    "mrs x10, dczid_el0",
    "mrs x11, midr_el1",
    "mrs x12, mpidr_el1",
    "mrs x13, s3_3_c14_c0_1",
    "msr tpidr_el0, x2",
    "msr pmcntenset_el0, x0",
    "msr fpcr, xzr",
    "msr nzcv, x3",
    "br x3",
    "blr x1",
    "ret",
    "ret x5",
    "mov x0, #7",
    "mov w0, #7",
    "mov x1, #0x20000",
    "mov x1, #0x50000",
    "mov x2, #0x7788",
    "mov w10, #-1",
    "mov x10, #-1",
    "mov x3, #0xffff0000",
    "mov x3, #0xffff000000000000",
    "mov x4, #-0x10001",
    "mov x5, #0x5555555555555555",
    "mov w6, #0x0f0f0f0f",
    "mov x7, #0",
    "mov w8, #0xffff0000",
    "mov w4, w2",
    "mov x5, x4",
    "mov x29, sp",
    "mov sp, x1",
    "mov wsp, w3",
    "mov x0, xzr",
    "mov w7, v0.s[0]",
    "mov x3, v2.d[1]",
    "umov w8, v4.h[0]",
    "umov w9, v31.b[15]",
    "umov w2, v3.s[3]",
    "mov v1.16b, v2.16b",
    "mov v1.8b, v2.8b",
    "movz x1, #0x1234, lsl #32",
    "movn w2, #0x10",
    "movk x2, #0x5566, lsl #16",
    "movk w3, #0xffff",
    "add x0, x0, #1",
    "add x1, x1, #0xFFC",
    "add sp, sp, #0x10",
    "add x0, sp, #8",
    "add w1, w2, #4095",
    "add x3, x4, #0x1000",
    "add x3, x4, #1, lsl #12",
    "adds x0, x1, #3",
    "sub x2, x3, #5",
    "subs x3, x3, #1",
    "sub sp, sp, #0x20",
    "add x0, x0, #-4",
    "add x0, x1, x2",
    "add w0, w1, w2, lsl #3",
    "sub x4, x5, x6, asr #7",
    "subs x1, x2, x3",
    "adds w4, w5, w6, lsr #2",
    "cmp x0, #1000",
    "cmp x4, #999",
    "cmp w1, #0",
    "cmn x2, #5",
    "cmp x4, x5",
    "cmp w6, w7, lsl #1",
    "cmn x1, x2",
    "neg x0, x1",
    "neg w2, w3, lsl #4",
    "and x0, x1, #0xff",
    "orr w2, w3, #0x80000000",
    "eor x4, x5, #0x5555555555555555",
    "ands x6, x7, #1",
    "tst x0, #7",
    "tst w1, #0x10",
    "and sp, x1, #0xfffffffffffffff0",
    "and x0, x1, x2",
    "bic w3, w4, w5",
    "orr x6, x7, x8, lsl #4",
    "orn w9, w10, w11",
    "eor x12, x13, x14, ror #5",
    "eon x1, x2, x3",
    "ands w4, w5, w6",
    "bics x7, x8, x9",
    "tst x1, x2",
    "tst w3, w4, lsr #2",
    "mvn w10, w10",
    "mvn x1, x2, lsl #3",
    "orr v0.16b, v1.16b, v2.16b",
    "orr v3.8b, v4.8b, v5.8b",
    "crc32b w0, w1, w2",
    "crc32h w0, w1, w2",
    "crc32w w0, w1, w2",
    "crc32x w10, w10, x9",
    "crc32cb w3, w4, w5",
    "crc32cx w6, w7, x8",
    "pacga x3, x0, x1",
    "pacga x7, x0, sp",
    "ldr x0, [x1]",
    "ldr x0, [x1, #8]",
    "str x0, [x1, #8]",
    "ldr w2, [x3, #4]",
    "str w4, [sp, #12]",
    "ldr x9, [x1, #56]",
    "ldr x5, [x1, #32760]",
    "ldr x5, [x1, #-8]",
    "ldr x5, [x1, #3]",
    "ldr x0, [sp, #16]!",
    "str x30, [sp, #-16]!",
    "ldr x30, [sp], #16",
    "str w1, [x2], #-4",
    "ldrb w0, [x1]",
    "strb w2, [x3, #4095]",
    "ldrh w4, [x5, #2]",
    "strh w6, [x7, #8190]",
    "ldur x0, [x1, #8]",
    "stur w2, [x3, #-1]",
    "ldr q1, [x1, #16]",
    "ldr q2, [x1, #32]",
    "str q3, [sp, #48]",
    "ldr h3, [x1, #48]",
    "str h0, [x2]",
    "ldr s4, [x5, #4]",
    "ldr d6, [x7, #8]",
    "str d8, [x9, #-8]",
    "ldr b10, [x11, #1]",
    "ldr q0, [x0], #16",
    "ldxr x2, [x1]",
    "ldxr w3, [x4]",
    "ldaxr x5, [sp]",
    "ldar w6, [x7]",
    "ldapr x8, [x9]",
    "ldapr w1, [x2]",
    "stxr w4, x2, [x1]",
    "stxr w5, w6, [x7]",
    "stlxr w8, x9, [x10]",
    "stlr wzr, [x1]",
    "stlr x3, [x4]",
    "ldadd x2, x4, [x1]",
    "ldadda w2, w4, [x1]",
    "ldaddl x2, x4, [x1]",
    "ldaddal x2, x4, [x1]",
    "ldclral x1, x2, [x3]",
    "ldeor w4, w5, [x6]",
    "ldsetal x7, x8, [sp]",
    "swp x1, x2, [x3]",
    "swpal w4, w4, [x1, #0]",
    "swpal w2, w4, [x1]",
    "swpa x5, x6, [x7]",
    "cas x1, x2, [x3]",
    "casa w4, w5, [x6]",
    "casl x7, x8, [x9]",
    "casal x4, x6, [x1]",
    "casal x2, x4, [x1]",
    "casp x2, x3, x4, x5, [x1]",
    "caspal w0, w1, w2, w3, [x4]",
    "caspa x6, x7, x8, x9, [sp]",
    "stg x1, [x1]",
    "stg x2, [sp, #32]",
    "stg sp, [x3, #-16]",
    "movi v0.4s, #0",
    "movi v1.2s, #0xff, lsl #8",
    "movi v2.16b, #0x7f",
    "movi v3.8b, #1",
    "movi v4.8h, #3",
    "movi v5.4h, #0x80, lsl #8",
    "movi v6.2d, #0",
    "movi v7.2d, #0xff00ff00ff00ff00",
    "movi v8.4s, #1, lsl #24",
    "udot v0.4s, v1.16b, v2.16b",
    "sdot v3.2s, v4.8b, v5.8b",
    "fmov d0, x0",
    "fmov x1, d2",
    "fmov s3, w4",
    "fmov w5, s6",
    "fmov d7, d8",
    "fmov h1, h2",
    "fneg h4, h3",
    "fneg s1, s2",
    "fabs d3, d4",
    "fsqrt s5, s6",
    "fadd h4, h3, h3",
    "fadd s0, s1, s2",
    "fsub d3, d4, d5",
    "fmul s6, s7, s8",
    "fdiv d9, d10, d11",
    "fmul v0.8h, v1.8h, v2.8h",
    "fadd v3.4h, v4.4h, v5.4h",
    "fsub v6.8h, v7.8h, v8.8h",
    "fdiv v9.4h, v10.4h, v11.4h",
    "fadd v0.4s, v1.4s, v2.4s",
    "fsub v3.2d, v4.2d, v5.2d",
    "fmul v6.2s, v7.2s, v8.2s",
    "fdiv v9.4s, v10.4s, v11.4s",
];

#[test]
fn every_form_matches_binutils() {
    let source = FORMS.join("\n");
    let ours = assemble(&source);
    assert_eq!(ours.len(), FORMS.len() * 4);
    let Some(theirs) = common::binutils(&source) else {
        eprintln!("skipped: aarch64-linux-gnu-binutils is not installed");
        return;
    };
    let mismatches: Vec<String> = FORMS
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let (a, b) = (&ours[i * 4..i * 4 + 4], &theirs[i * 4..i * 4 + 4]);
            (a != b).then(|| {
                let word = |w: &[u8]| u32::from_le_bytes(w.try_into().unwrap());
                format!("{line}: {:08x}, binutils {:08x}", word(a), word(b))
            })
        })
        .collect();
    assert!(
        mismatches.is_empty(),
        "the test assembler and binutils differ:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn branches_go_to_their_labels() {
    let source = "
        b 1f            // 0: forward to 4
    1:  cbnz w4, 1b     // 4: to itself
    2:  b.ne 1b         // 8: back to 4
    1:  tbz x1, #33, 2b // 12: back to 8
        bl 1b           // 16: back to 12
    loop: b loop        // 20
        b .-12          // 24: to 12
        b .+8           // 28: to 36
        b.eq loop       // 32: back to 20
        cbz x0, 1f      // 36: forward to 44
        nop
    1:  b 2f            // 44: forward to 48
    2:
        b 2b            // 48: to itself
    ";
    let words: Vec<u32> = assemble(source)
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let field = |w: u32, shift: u32, width: u32| {
        let v = (w >> shift) & ((1 << width) - 1);
        let signed = (v as i32) << (32 - width) >> (32 - width);
        signed * 4
    };
    let offsets: Vec<i32> = words
        .iter()
        .map(|&w| match w >> 24 {
            0x14..=0x17 | 0x94..=0x97 => field(w, 0, 26),
            0x54 | 0x34 | 0x35 | 0xB4 | 0xB5 => field(w, 5, 19),
            0xB6 | 0x36 => field(w, 5, 14),
            _ => 0,
        })
        .collect();
    assert_eq!(offsets, [4, 0, -4, -4, -4, 0, -12, 8, -12, 8, 0, 4, 0]);
    if let Some(theirs) = common::binutils(source) {
        assert_eq!(assemble(source), theirs);
    }
    // A named label may start with a dot, as local labels do.
    assert_eq!(
        common::assemble(".Lloop: nop\nb .Lloop"),
        [0xD503201Fu32, 0x17FFFFFF].map(u32::to_le_bytes).concat()
    );
}

#[test]
fn refuses_what_it_does_not_know_with_the_line() {
    for (source, want) in [
        ("nop\nfrobnicate x0", "line 2"),
        ("mov x0, #0x123456789", "can't be moved"),
        ("add x0, w1, #1", "different widths"),
        ("b 1b", "no label for 1b"),
        ("ldr x0, [x1, #32768]", "out of range"),
        ("tst x0, #0", "not a logical immediate"),
        ("casp x1, x2, x4, x5, [x0]", "pairs"),
        ("mrs x0, foo_el0", "unknown system register"),
        ("a:\na: nop", "defined twice"),
        ("add x0, xzr, #1", "zero register"),
        ("add xzr, x0, #1", "zero register"),
        ("orr xzr, x0, #1", "zero register"),
        ("stg xzr, [x1]", "zero register"),
        ("pacga x0, x1, xzr", "zero register"),
        ("add x0, x0, #-9223372036854775808", "out of range"),
    ] {
        let err = try_assemble(source).unwrap_err();
        assert!(err.contains(want), "{source:?}: {err}");
    }
}
