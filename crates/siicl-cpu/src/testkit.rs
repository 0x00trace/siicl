//! An assembler for the AArch64 programs that tests write, so that the tests need no binutils and
//! run on Windows too. It knows the instructions the tests use and a few more of the same kinds,
//! in the syntax of the GNU assembler. tests/assembler.rs checks what it makes against
//! aarch64-linux-gnu-as, word for word, where that is installed.
//!
//! A program is lines of instructions, \`//\` comments and labels: named ones (\`loop:\`) and
//! numbered ones (\`1:\`, referred to as \`1b\` and \`1f\`). A branch can also go to \`.\`, \`.+N\` or
//! \`.-N\`, relative to the branch. \`.word\` and \`.inst\` put 32-bit words. The program starts at
//! address 0; branches are relative, so it runs wherever it is loaded.

use std::collections::HashMap;

/// Assemble \`source\`, and panic with the line and the reason if it can't.
pub fn assemble(source: &str) -> Vec<u8> {
    try_assemble(source).unwrap_or_else(|err| panic!("{err}"))
}

/// Assemble \`source\` into little-endian instruction words.
pub fn try_assemble(source: &str) -> Result<Vec<u8>, String> {
    let program = Program::parse(source)?;
    let mut out = Vec::with_capacity(program.statements.len() * 4);
    for (index, statement) in program.statements.iter().enumerate() {
        let pc = index as u64 * 4;
        let word = encode(&program, index, pc, statement.text)
            .map_err(|err| format!("line {}: {err}: {}", statement.line, statement.text))?;
        out.extend_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

struct Statement<'a> {
    line: usize,
    text: &'a str,
}

struct Program<'a> {
    statements: Vec<Statement<'a>>,
    /// Named labels and the statement index they are at.
    named: HashMap<&'a str, usize>,
    /// Numbered labels: (number, statement index), in the order they are defined.
    numbered: Vec<(u32, usize)>,
}

impl<'a> Program<'a> {
    fn parse(source: &'a str) -> Result<Self, String> {
        let mut program = Program {
            statements: Vec::new(),
            named: HashMap::new(),
            numbered: Vec::new(),
        };
        for (number, line) in source.lines().enumerate() {
            let line_number = number + 1;
            let code = line.find("//").map_or(line, |at| &line[..at]);
            for statement in code.split(';') {
                let mut rest = statement.trim();
                // Labels before the instruction.
                while let Some(colon) = rest.find(':') {
                    let name = rest[..colon].trim();
                    if name.is_empty()
                        || !name
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
                    {
                        break;
                    }
                    let at = program.statements.len();
                    if let Ok(n) = name.parse::<u32>() {
                        program.numbered.push((n, at));
                    } else if program.named.insert(name, at).is_some() {
                        return Err(format!("line {line_number}: label {name} is defined twice"));
                    }
                    rest = rest[colon + 1..].trim();
                }
                if rest.is_empty() || rest == ".text" {
                    continue;
                }
                program.statements.push(Statement {
                    line: line_number,
                    text: rest,
                });
            }
        }
        Ok(program)
    }

    /// The address of a branch target, for the statement at \`index\`.
    fn target(&self, index: usize, pc: u64, text: &str) -> Result<u64, String> {
        let text = text.trim();
        if let Some(&at) = self.named.get(text) {
            return Ok(at as u64 * 4);
        }
        if let Some(offset) = text.strip_prefix('.') {
            let offset = offset.trim();
            if offset.is_empty() {
                return Ok(pc);
            }
            let value = if let Some(n) = offset.strip_prefix('+') {
                parse_int(n.trim())?
            } else if let Some(n) = offset.strip_prefix('-') {
                parse_int(n.trim())?.wrapping_neg()
            } else {
                return Err(format!("unknown target {text}"));
            };
            return Ok(pc.wrapping_add(value as u64));
        }
        let numbered = |digits: &str| {
            digits
                .parse::<u32>()
                .map_err(|_| format!("unknown target {text}"))
        };
        let found = if let Some(digits) = text
            .strip_suffix('b')
            .filter(|d| d.bytes().all(|b| b.is_ascii_digit()))
        {
            let n = numbered(digits)?;
            self.numbered
                .iter()
                .rev()
                .find(|&&(m, at)| m == n && at <= index)
                .map(|&(_, at)| at)
        } else if let Some(digits) = text
            .strip_suffix('f')
            .filter(|d| d.bytes().all(|b| b.is_ascii_digit()))
        {
            let n = numbered(digits)?;
            self.numbered
                .iter()
                .find(|&&(m, at)| m == n && at > index)
                .map(|&(_, at)| at)
        } else {
            self.named.get(text).copied()
        };
        found
            .map(|at| at as u64 * 4)
            .ok_or_else(|| format!("no label for {text}"))
    }
}

fn parse_int(text: &str) -> Result<i64, String> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest.trim()),
        None => (false, text),
    };
    let value = if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else {
        digits.parse::<u64>()
    }
    .map_err(|_| format!("not a number: {text}"))?;
    Ok(if negative {
        (value as i64).wrapping_neg()
    } else {
        value as i64
    })
}

/// A general-purpose register: 0 to 30, or 31 for the zero register or the stack pointer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Gp {
    n: u32,
    wide: bool,
    sp: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum Operand {
    R(Gp),
    /// A scalar FP or SIMD register; size is log2 of its bytes (b 0, h 1, s 2, d 3, q 4).
    Fp {
        n: u32,
        size: u32,
    },
    /// A vector: log2 of its element's bytes, and whether it is 128 bits (Q).
    Vector {
        n: u32,
        size: u32,
        q: bool,
    },
    /// One element of a vector.
    Element {
        n: u32,
        size: u32,
        index: u32,
    },
    Imm(i64),
    /// [base, #offset], with ! for pre-index.
    Memory {
        base: Gp,
        offset: i64,
        writeback: bool,
    },
    /// A shift: lsl, lsr, asr or ror (0 to 3) and its amount.
    Shift {
        kind: u32,
        amount: u32,
    },
    /// Anything else: a label, a system register or a barrier option.
    Name(String),
}

fn parse_gp(text: &str) -> Option<Gp> {
    let named = match text {
        "sp" => Some(Gp {
            n: 31,
            wide: true,
            sp: true,
        }),
        "wsp" => Some(Gp {
            n: 31,
            wide: false,
            sp: true,
        }),
        "xzr" => Some(Gp {
            n: 31,
            wide: true,
            sp: false,
        }),
        "wzr" => Some(Gp {
            n: 31,
            wide: false,
            sp: false,
        }),
        "lr" => Some(Gp {
            n: 30,
            wide: true,
            sp: false,
        }),
        "fp" => Some(Gp {
            n: 29,
            wide: true,
            sp: false,
        }),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let wide = match text.as_bytes().first()? {
        b'x' => true,
        b'w' => false,
        _ => return None,
    };
    let n: u32 = text[1..].parse().ok()?;
    (n <= 30 && !text[1..].starts_with('+')).then_some(Gp { n, wide, sp: false })
}

fn fp_size(c: u8) -> Option<u32> {
    Some(match c {
        b'b' => 0,
        b'h' => 1,
        b's' => 2,
        b'd' => 3,
        b'q' => 4,
        _ => return None,
    })
}

fn parse_operand(text: &str) -> Result<Operand, String> {
    let text = text.trim();
    let lower = text.to_ascii_lowercase();
    if let Some(imm) = lower.strip_prefix('#') {
        return parse_int(imm).map(Operand::Imm);
    }
    // An immediate may also be written without its #.
    if lower
        .trim_start_matches('-')
        .starts_with(|c: char| c.is_ascii_digit())
        && let Ok(value) = parse_int(&lower)
    {
        return Ok(Operand::Imm(value));
    }
    if lower.starts_with('[') {
        let (inner, writeback) = match lower.strip_suffix('!') {
            Some(rest) => (rest.trim(), true),
            None => (lower.as_str(), false),
        };
        let inner = inner
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or("bad address")?;
        let mut parts = inner.split(',');
        let base = parse_gp(parts.next().unwrap_or("").trim())
            .filter(|r| r.wide)
            .ok_or("bad base register")?;
        let offset = match parts.next() {
            Some(imm) => parse_int(imm.trim().strip_prefix('#').unwrap_or(imm.trim()))?,
            None => 0,
        };
        if parts.next().is_some() {
            return Err("address with an index register".into());
        }
        return Ok(Operand::Memory {
            base,
            offset,
            writeback,
        });
    }
    if let Some((kind, amount)) = lower.split_once(char::is_whitespace) {
        let kind = match kind {
            "lsl" => Some(0),
            "lsr" => Some(1),
            "asr" => Some(2),
            "ror" => Some(3),
            _ => None,
        };
        if let Some(kind) = kind {
            let amount = parse_int(amount.trim().trim_start_matches('#'))?;
            return Ok(Operand::Shift {
                kind,
                amount: amount as u32,
            });
        }
    }
    if let Some(gp) = parse_gp(&lower) {
        return Ok(Operand::R(gp));
    }
    if let Some(rest) = lower.strip_prefix('v')
        && let Some((n, arrangement)) = rest.split_once('.')
        && let Ok(n) = n.parse::<u32>()
        && n < 32
    {
        return parse_vector(n, arrangement).ok_or_else(|| format!("bad vector register {text}"));
    }
    if let Some(size) = lower.as_bytes().first().and_then(|&c| fp_size(c))
        && let Ok(n) = lower[1..].parse::<u32>()
        && n < 32
    {
        return Ok(Operand::Fp { n, size });
    }
    Ok(Operand::Name(lower))
}

/// Vn.<arrangement> or Vn.<size>[index], from the text after the dot.
fn parse_vector(n: u32, arrangement: &str) -> Option<Operand> {
    if let Some((size, index)) = arrangement.split_once('[') {
        let size = fp_size(*size.as_bytes().first()?)
            .filter(|&s| s < 4 && arrangement.find('[') == Some(1))?;
        let index = index.strip_suffix(']')?.parse().ok()?;
        return Some(Operand::Element { n, size, index });
    }
    let (count, size) = arrangement.split_at(arrangement.len().checked_sub(1)?);
    let size = fp_size(*size.as_bytes().first()?).filter(|&s| s < 4)?;
    let bits = count.parse::<u32>().ok()?.checked_shl(size + 3)?;
    (bits == 64 || bits == 128).then_some(Operand::Vector {
        n,
        size,
        q: bits == 128,
    })
}

/// Split operands at commas outside brackets.
fn split_operands(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    for (i, c) in text.char_indices() {
        match c {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = text[start..].trim();
    if !last.is_empty() {
        out.push(last);
    }
    out
}

fn sf(r: Gp) -> u32 {
    u32::from(r.wide) << 31
}

fn reg(r: Gp, allow_sp: bool) -> Result<u32, String> {
    if r.sp && !allow_sp {
        return Err("the stack pointer is not allowed here".into());
    }
    if r.n == 31 && !r.sp && allow_sp {
        return Err("the zero register is not allowed here".into());
    }
    Ok(r.n)
}

/// A register that may be the zero register but not the stack pointer.
fn rz(r: Gp) -> Result<u32, String> {
    reg(r, false)
}

/// A register that may be the stack pointer but not the zero register.
fn rsp(r: Gp) -> Result<u32, String> {
    reg(r, true)
}

fn same_width(regs: &[Gp]) -> Result<(), String> {
    if regs.windows(2).any(|w| w[0].wide != w[1].wide) {
        return Err("registers of different widths".into());
    }
    Ok(())
}

fn bits(value: i64, width: u32, what: &str) -> Result<u32, String> {
    let limit = 1i64 << width;
    if value < 0 || value >= limit {
        return Err(format!("{what} {value} out of range"));
    }
    Ok(value as u32)
}

/// A signed field of \`width\` bits.
fn signed(value: i64, width: u32, what: &str) -> Result<u32, String> {
    let half = 1i64 << (width - 1);
    if value < -half || value >= half {
        return Err(format!("{what} {value} out of range"));
    }
    Ok((value as u32) & ((1u32 << width) - 1))
}

/// The N:immr:imms fields of a logical immediate, if the value has one.
fn bitmask(value: u64, wide: bool) -> Option<u32> {
    let width = if wide { 64 } else { 32 };
    let all = if wide { u64::MAX } else { 0xFFFF_FFFF };
    let value = value & all;
    if value == 0 || value == all {
        return None;
    }
    let mut size = width;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if value & mask != (value >> half) & mask {
            break;
        }
        size = half;
    }
    let mask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let element = value & mask;
    let ones = element.count_ones();
    let run = if ones == 64 {
        u64::MAX
    } else {
        (1u64 << ones) - 1
    };
    let rotate_right = |v: u64, r: u32| {
        if r == 0 {
            v
        } else {
            ((v >> r) | (v << (size - r))) & mask
        }
    };
    let r = (0..size).find(|&r| rotate_right(element, r) == run)?;
    let immr = (size - r) % size;
    let n = u32::from(size == 64);
    let imms = ((0x3Fu32 << (size.trailing_zeros() + 1)) & 0x3F) | (ones - 1);
    Some(n << 22 | immr << 16 | imms << 10)
}

fn condition(name: &str) -> Option<u32> {
    let all = [
        "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al",
        "nv",
    ];
    match name {
        "cs" => Some(2),
        "cc" => Some(3),
        _ => all.iter().position(|&c| c == name).map(|i| i as u32),
    }
}

/// op0, op1, CRn, CRm and op2 of the system registers that tests read and write.
fn system_register(name: &str) -> Option<u32> {
    let (op0, op1, crn, crm, op2) = match name {
        "nzcv" => (3, 3, 4, 2, 0),
        "fpcr" => (3, 3, 4, 4, 0),
        "fpsr" => (3, 3, 4, 4, 1),
        "ctr_el0" => (3, 3, 0, 0, 1),
        "dczid_el0" => (3, 3, 0, 0, 7),
        "tpidr_el0" => (3, 3, 13, 0, 2),
        "tpidrro_el0" => (3, 3, 13, 0, 3),
        "cntfrq_el0" => (3, 3, 14, 0, 0),
        "cntpct_el0" => (3, 3, 14, 0, 1),
        "cntvct_el0" => (3, 3, 14, 0, 2),
        "pmcr_el0" => (3, 3, 9, 12, 0),
        "pmcntenset_el0" => (3, 3, 9, 12, 1),
        "midr_el1" => (3, 0, 0, 0, 0),
        "mpidr_el1" => (3, 0, 0, 0, 5),
        _ => {
            // The generic name s<op0>_<op1>_c<n>_c<m>_<op2>.
            let parts: Vec<&str> = name.strip_prefix('s')?.split('_').collect();
            let [op0, op1, crn, crm, op2] = parts[..] else {
                return None;
            };
            (
                op0.parse().ok()?,
                op1.parse().ok()?,
                crn.strip_prefix('c')?.parse().ok()?,
                crm.strip_prefix('c')?.parse().ok()?,
                op2.parse().ok()?,
            )
        }
    };
    let fields: [u32; 5] = [op0, op1, crn, crm, op2];
    if !(2..=3).contains(&fields[0])
        || fields[1] > 7
        || fields[2] > 15
        || fields[3] > 15
        || fields[4] > 7
    {
        return None;
    }
    Some(
        (fields[0] - 2) << 19 | fields[1] << 16 | fields[2] << 12 | fields[3] << 8 | fields[4] << 5,
    )
}

fn barrier_option(name: &str) -> Option<u32> {
    Some(match name {
        "sy" => 15,
        "st" => 14,
        "ld" => 13,
        "ish" => 11,
        "ishst" => 10,
        "ishld" => 9,
        "nsh" => 7,
        "nshst" => 6,
        "nshld" => 5,
        "osh" => 3,
        "oshst" => 2,
        "oshld" => 1,
        _ => return None,
    })
}

fn encode(program: &Program, index: usize, pc: u64, text: &str) -> Result<u32, String> {
    let (mnemonic, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    let mnemonic = mnemonic.to_ascii_lowercase();
    let raw: Vec<&str> = split_operands(rest);
    let ops: Vec<Operand> = raw
        .iter()
        .map(|o| parse_operand(o))
        .collect::<Result<_, _>>()?;
    let m = mnemonic.as_str();
    let branch = |at: usize| -> Result<i64, String> {
        let target = program.target(index, pc, raw.get(at).ok_or("missing target")?)?;
        let offset = target.wrapping_sub(pc) as i64;
        if offset % 4 != 0 {
            return Err("branch to an unaligned address".into());
        }
        Ok(offset / 4)
    };
    use Operand::*;

    // Instructions without operands.
    let fixed = match m {
        "nop" => Some(0xD503201F),
        "yield" => Some(0xD503203F),
        "wfe" => Some(0xD503205F),
        "wfi" => Some(0xD503207F),
        "sev" => Some(0xD503209F),
        "sevl" => Some(0xD50320BF),
        "xpaclri" => Some(0xD50320FF),
        "paciasp" => Some(0xD503233F),
        "pacibsp" => Some(0xD503237F),
        "autiasp" => Some(0xD50323BF),
        "autibsp" => Some(0xD50323FF),
        "isb" => Some(0xD5033FDF),
        _ => None,
    };
    if let Some(word) = fixed {
        if !ops.is_empty() {
            return Err(format!("{m} takes no operands"));
        }
        return Ok(word);
    }

    match (m, ops.as_slice()) {
        (".word" | ".inst", [Imm(v)]) => {
            if *v < i64::from(i32::MIN) || *v > i64::from(u32::MAX) {
                return Err("word out of range".into());
            }
            Ok(*v as u32)
        }
        ("svc", [Imm(v)]) => Ok(0xD4000001 | bits(*v, 16, "immediate")? << 5),
        ("brk", [Imm(v)]) => Ok(0xD4200000 | bits(*v, 16, "immediate")? << 5),
        ("udf", [Imm(v)]) => bits(*v, 16, "immediate"),
        ("dmb" | "dsb", [Name(option)]) => {
            let crm =
                barrier_option(option).ok_or_else(|| format!("unknown barrier option {option}"))?;
            Ok(if m == "dmb" { 0xD50330BF } else { 0xD503309F } | crm << 8)
        }
        ("mrs", [R(rt), Name(name)]) if rt.wide => {
            let sysreg =
                system_register(name).ok_or_else(|| format!("unknown system register {name}"))?;
            Ok(0xD5300000 | sysreg | rz(*rt)?)
        }
        ("msr", [Name(name), R(rt)]) if rt.wide => {
            let sysreg =
                system_register(name).ok_or_else(|| format!("unknown system register {name}"))?;
            Ok(0xD5100000 | sysreg | rz(*rt)?)
        }

        ("adr", [R(rd), _]) if rd.wide => {
            let target = program.target(index, pc, raw.get(1).ok_or("missing target")?)?;
            let imm = signed(target.wrapping_sub(pc) as i64, 21, "address offset")?;
            Ok(0x10000000 | (imm & 3) << 29 | (imm >> 2) << 5 | rz(*rd)?)
        }

        // Branches.
        ("b", [_]) => Ok(0x14000000 | signed(branch(0)?, 26, "branch offset")?),
        ("bl", [_]) => Ok(0x94000000 | signed(branch(0)?, 26, "branch offset")?),
        (_, [_]) if m.starts_with("b.") => {
            let cond = condition(&m[2..]).ok_or_else(|| format!("unknown condition {m}"))?;
            Ok(0x54000000 | signed(branch(0)?, 19, "branch offset")? << 5 | cond)
        }
        ("cbz" | "cbnz", [R(rt), _]) => {
            let op = u32::from(m == "cbnz") << 24;
            Ok(
                sf(*rt)
                    | 0x34000000
                    | op
                    | signed(branch(1)?, 19, "branch offset")? << 5
                    | rz(*rt)?,
            )
        }
        ("tbz" | "tbnz", [R(rt), Imm(bit), _]) => {
            let bit = bits(*bit, 6, "bit")?;
            let op = u32::from(m == "tbnz") << 24;
            Ok((bit >> 5) << 31
                | 0x36000000
                | op
                | (bit & 31) << 19
                | signed(branch(2)?, 14, "branch offset")? << 5
                | rz(*rt)?)
        }
        ("br", [R(rn)]) if rn.wide => Ok(0xD61F0000 | rz(*rn)? << 5),
        ("blr", [R(rn)]) if rn.wide => Ok(0xD63F0000 | rz(*rn)? << 5),
        ("ret", []) => Ok(0xD65F03C0),
        ("ret", [R(rn)]) if rn.wide => Ok(0xD65F0000 | rz(*rn)? << 5),

        // Moves.
        ("mov", [R(rd), Imm(v)]) => mov_immediate(*rd, *v),
        ("mov", [R(rd), R(rn)]) if rd.sp || rn.sp => {
            same_width(&[*rd, *rn])?;
            Ok(sf(*rd) | 0x11000000 | rsp(*rn)? << 5 | rsp(*rd)?)
        }
        ("mov", [R(rd), R(rm)]) => {
            same_width(&[*rd, *rm])?;
            Ok(sf(*rd) | 0x2A0003E0 | rz(*rm)? << 16 | rz(*rd)?)
        }
        ("mov" | "umov", [R(rd), Element { n, size, index }]) => {
            if (*size == 3) != rd.wide || (m == "mov" && *size < 2) {
                return Err("element size and register width differ".into());
            }
            let imm5 = (index << (size + 1)) | (1 << size);
            if imm5 >= 32 {
                return Err("element index out of range".into());
            }
            Ok(u32::from(rd.wide) << 30 | 0x0E003C00 | imm5 << 16 | n << 5 | rz(*rd)?)
        }
        ("mov", [Vector { n: d, size: 0, q }, Vector { n, size: 0, q: q2 }]) if q == q2 => {
            Ok(u32::from(*q) << 30 | 0x0EA01C00 | n << 16 | n << 5 | d)
        }
        ("movz" | "movn" | "movk", [R(rd), Imm(v), rest @ ..]) => {
            let shift = match rest {
                [] => 0,
                [Shift { kind: 0, amount }] => *amount,
                _ => return Err("bad shift".into()),
            };
            if shift % 16 != 0 || shift >= if rd.wide { 64 } else { 32 } {
                return Err("bad shift".into());
            }
            let opc = match m {
                "movn" => 0,
                "movz" => 2,
                _ => 3,
            };
            Ok(sf(*rd)
                | opc << 29
                | 0x12800000
                | (shift / 16) << 21
                | bits(*v, 16, "immediate")? << 5
                | rz(*rd)?)
        }

        // Arithmetic.
        ("add" | "adds" | "sub" | "subs", [R(rd), R(rn), Imm(v), rest @ ..]) => {
            let (op, s) = (u32::from(m.starts_with("sub")), u32::from(m.ends_with('s')));
            add_immediate(op, s, *rd, *rn, *v, rest)
        }
        ("add" | "adds" | "sub" | "subs", [R(rd), R(rn), R(rm), rest @ ..]) => {
            let (op, s) = (u32::from(m.starts_with("sub")), u32::from(m.ends_with('s')));
            add_register(op, s, *rd, *rn, *rm, rest)
        }
        ("cmp" | "cmn", [R(rn), Imm(v), rest @ ..]) => {
            let zr = Gp {
                n: 31,
                wide: rn.wide,
                sp: false,
            };
            add_immediate(u32::from(m == "cmp"), 1, zr, *rn, *v, rest)
        }
        ("cmp" | "cmn", [R(rn), R(rm), rest @ ..]) => {
            let zr = Gp {
                n: 31,
                wide: rn.wide,
                sp: false,
            };
            add_register(u32::from(m == "cmp"), 1, zr, *rn, *rm, rest)
        }
        ("neg", [R(rd), R(rm), rest @ ..]) => {
            let zr = Gp {
                n: 31,
                wide: rd.wide,
                sp: false,
            };
            add_register(1, 0, *rd, zr, *rm, rest)
        }

        // Logical.
        ("and" | "orr" | "eor" | "ands", [R(rd), R(rn), Imm(v)]) => {
            let opc = ["and", "orr", "eor", "ands"]
                .iter()
                .position(|&x| x == m)
                .unwrap_or(0) as u32;
            logical_immediate(opc, *rd, *rn, *v)
        }
        ("tst", [R(rn), Imm(v)]) => logical_immediate(
            3,
            Gp {
                n: 31,
                wide: rn.wide,
                sp: false,
            },
            *rn,
            *v,
        ),
        (
            "and" | "bic" | "orr" | "orn" | "eor" | "eon" | "ands" | "bics",
            [R(rd), R(rn), R(rm), rest @ ..],
        ) => {
            let i = ["and", "bic", "orr", "orn", "eor", "eon", "ands", "bics"]
                .iter()
                .position(|&x| x == m)
                .unwrap_or(0) as u32;
            logical_register(i >> 1, i & 1, *rd, *rn, *rm, rest)
        }
        ("tst", [R(rn), R(rm), rest @ ..]) => logical_register(
            3,
            0,
            Gp {
                n: 31,
                wide: rn.wide,
                sp: false,
            },
            *rn,
            *rm,
            rest,
        ),
        ("mvn", [R(rd), R(rm), rest @ ..]) => logical_register(
            1,
            1,
            *rd,
            Gp {
                n: 31,
                wide: rd.wide,
                sp: false,
            },
            *rm,
            rest,
        ),
        (
            "orr",
            [
                Vector { n: d, size: 0, q },
                Vector { n, size: 0, q: q2 },
                Vector {
                    n: m2,
                    size: 0,
                    q: q3,
                },
            ],
        ) if q == q2 && q == q3 => Ok(u32::from(*q) << 30 | 0x0EA01C00 | m2 << 16 | n << 5 | d),

        // CRC32 and pointer authentication.
        (_, [R(rd), R(rn), R(rm)]) if m.starts_with("crc32") => {
            let (c, size) = match m.strip_prefix("crc32c") {
                Some(s) => (1, s),
                None => (0, &m[5..]),
            };
            let sz = ["b", "h", "w", "x"]
                .iter()
                .position(|&x| x == size)
                .ok_or("unknown crc32 size")? as u32;
            if rd.wide || rn.wide || rm.wide != (sz == 3) {
                return Err("bad register widths".into());
            }
            Ok(u32::from(sz == 3) << 31
                | 0x1AC04000
                | rz(*rm)? << 16
                | c << 12
                | sz << 10
                | rz(*rn)? << 5
                | rz(*rd)?)
        }
        ("pacga", [R(rd), R(rn), R(rm)]) if rd.wide && rn.wide && rm.wide => {
            let rm = rsp(*rm)?;
            Ok(0x9AC03000 | rm << 16 | rz(*rn)? << 5 | rz(*rd)?)
        }

        // Loads and stores.
        (
            "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldur" | "stur",
            [
                rt,
                Memory {
                    base,
                    offset,
                    writeback,
                },
                rest @ ..,
            ],
        ) => load_store(m, rt, *base, *offset, *writeback, rest),
        (
            "ldxr" | "ldaxr" | "ldar" | "ldapr",
            [
                R(rt),
                Memory {
                    base,
                    offset: 0,
                    writeback: false,
                },
            ],
        ) => {
            let size = 2 | u32::from(rt.wide);
            let word = match m {
                "ldxr" => 0x085F7C00,
                "ldaxr" => 0x085FFC00,
                "ldar" => 0x08DFFC00,
                _ => 0x38BFC000,
            };
            Ok(size << 30 | word | rsp(*base)? << 5 | rz(*rt)?)
        }
        (
            "stlr",
            [
                R(rt),
                Memory {
                    base,
                    offset: 0,
                    writeback: false,
                },
            ],
        ) => Ok((2 | u32::from(rt.wide)) << 30 | 0x089FFC00 | rsp(*base)? << 5 | rz(*rt)?),
        (
            "stxr" | "stlxr",
            [
                R(rs),
                R(rt),
                Memory {
                    base,
                    offset: 0,
                    writeback: false,
                },
            ],
        ) if !rs.wide => {
            let o0 = u32::from(m == "stlxr") << 15;
            Ok((2 | u32::from(rt.wide)) << 30
                | 0x08007C00
                | rz(*rs)? << 16
                | o0
                | rsp(*base)? << 5
                | rz(*rt)?)
        }
        (
            _,
            [
                R(rs),
                R(rt),
                Memory {
                    base,
                    offset: 0,
                    writeback: false,
                },
            ],
        ) if atomic(m).is_some() => {
            same_width(&[*rs, *rt])?;
            let (a, r, word) = atomic(m).unwrap_or_default();
            Ok((2 | u32::from(rt.wide)) << 30
                | word
                | a << 23
                | r << 22
                | rz(*rs)? << 16
                | rsp(*base)? << 5
                | rz(*rt)?)
        }
        (
            _,
            [
                R(rs),
                R(rs2),
                R(rt),
                R(rt2),
                Memory {
                    base,
                    offset: 0,
                    writeback: false,
                },
            ],
        ) if m.starts_with("casp") => {
            same_width(&[*rs, *rs2, *rt, *rt2])?;
            if rs.n % 2 != 0 || rt.n % 2 != 0 || rs2.n != rs.n + 1 || rt2.n != rt.n + 1 {
                return Err("casp needs pairs of consecutive registers, the first even".into());
            }
            let (l, o0) = match m {
                "casp" => (0, 0),
                "caspa" => (1, 0),
                "caspl" => (0, 1),
                "caspal" => (1, 1),
                _ => return Err(format!("unknown instruction {m}")),
            };
            Ok(u32::from(rt.wide) << 30
                | 0x08207C00
                | l << 22
                | rs.n << 16
                | o0 << 15
                | rsp(*base)? << 5
                | rt.n)
        }
        (
            "stg",
            [
                R(rt),
                Memory {
                    base,
                    offset,
                    writeback: false,
                },
            ],
        ) if rt.wide => {
            if offset % 16 != 0 {
                return Err("stg offset must be a multiple of 16".into());
            }
            Ok(0xD9200800 | signed(offset / 16, 9, "offset")? << 12 | rsp(*base)? << 5 | rsp(*rt)?)
        }

        // SIMD and floating point.
        ("movi", [Vector { n, size, q }, Imm(v), rest @ ..]) => movi(*n, *size, *q, *v, rest),
        (
            "udot" | "sdot",
            [
                Vector { n: d, size: 2, q },
                Vector { n, size: 0, q: q2 },
                Vector {
                    n: m2,
                    size: 0,
                    q: q3,
                },
            ],
        ) if q == q2 && q == q3 => Ok(u32::from(*q) << 30
            | u32::from(m == "udot") << 29
            | 0x0E809400
            | m2 << 16
            | n << 5
            | d),
        ("fmov", [Fp { n, size }, R(rn)])
            if (*size == 3 && rn.wide) || (*size == 2 && !rn.wide) =>
        {
            Ok(if rn.wide { 0x9E670000 } else { 0x1E270000 } | rz(*rn)? << 5 | n)
        }
        ("fmov", [R(rd), Fp { n, size }])
            if (*size == 3 && rd.wide) || (*size == 2 && !rd.wide) =>
        {
            Ok(if rd.wide { 0x9E660000 } else { 0x1E260000 } | n << 5 | rz(*rd)?)
        }
        ("fmov" | "fabs" | "fneg" | "fsqrt", [Fp { n: d, size }, Fp { n, size: size2 }])
            if size == size2 =>
        {
            let opcode = ["fmov", "fabs", "fneg", "fsqrt"]
                .iter()
                .position(|&x| x == m)
                .unwrap_or(0) as u32;
            Ok(0x1E204000 | ftype(*size)? << 22 | opcode << 15 | n << 5 | d)
        }
        (
            "fmul" | "fdiv" | "fadd" | "fsub",
            [
                Fp { n: d, size },
                Fp { n, size: s2 },
                Fp { n: m2, size: s3 },
            ],
        ) if size == s2 && size == s3 => {
            let opcode = ["fmul", "fdiv", "fadd", "fsub"]
                .iter()
                .position(|&x| x == m)
                .unwrap_or(0) as u32;
            Ok(0x1E200800 | ftype(*size)? << 22 | m2 << 16 | opcode << 12 | n << 5 | d)
        }
        (
            "fmul" | "fdiv" | "fadd" | "fsub",
            [
                Vector { n: d, size, q },
                Vector { n, size: s2, q: q2 },
                Vector {
                    n: m2,
                    size: s3,
                    q: q3,
                },
            ],
        ) if size == s2 && size == s3 && q == q2 && q == q3 => {
            let word = match (m, size) {
                ("fadd", 1) => 0x0E401400,
                ("fsub", 1) => 0x0EC01400,
                ("fmul", 1) => 0x2E401C00,
                ("fdiv", 1) => 0x2E403C00,
                ("fadd", 2 | 3) => 0x0E20D400,
                ("fsub", 2 | 3) => 0x0EA0D400,
                ("fmul", 2 | 3) => 0x2E20DC00,
                ("fdiv", 2 | 3) => 0x2E20FC00,
                _ => return Err("bad arrangement".into()),
            };
            if *size == 3 && !q {
                return Err("bad arrangement".into());
            }
            Ok(u32::from(*q) << 30 | word | u32::from(*size == 3) << 22 | m2 << 16 | n << 5 | d)
        }
        _ => Err(format!("unknown instruction or operands for {m}")),
    }
}

fn ftype(size: u32) -> Result<u32, String> {
    match size {
        1 => Ok(3),
        2 => Ok(0),
        3 => Ok(1),
        _ => Err("bad floating-point register".into()),
    }
}

/// A, R and the base word of an atomic memory instruction.
fn atomic(m: &str) -> Option<(u32, u32, u32)> {
    let (base, order) = [
        ("ldadd", 0x38200000),
        ("ldclr", 0x38201000),
        ("ldeor", 0x38202000),
        ("ldset", 0x38203000),
        ("swp", 0x38208000),
        ("cas", 0x08A07C00),
    ]
    .iter()
    .find_map(|&(name, word)| m.strip_prefix(name).map(|order| ((name, word), order)))?;
    let (a, r) = match order {
        "" => (0, 0),
        "a" => (1, 0),
        "l" => (0, 1),
        "al" => (1, 1),
        _ => return None,
    };
    if base.0 == "cas" {
        // CAS has L at bit 22 and o0 at bit 15.
        return Some((0, 0, base.1 | a << 22 | r << 15));
    }
    Some((a, r, base.1))
}

fn mov_immediate(rd: Gp, value: i64) -> Result<u32, String> {
    let width = if rd.wide { 64 } else { 32 };
    if !rd.wide && (value > i64::from(u32::MAX) || value < i64::from(i32::MIN)) {
        return Err("immediate out of range".into());
    }
    let all = if rd.wide { u64::MAX } else { 0xFFFF_FFFF };
    let value = value as u64 & all;
    let single = |v: u64| (0..width / 16).find(|&hw| v & !(0xFFFFu64 << (hw * 16)) == 0);
    if let Some(hw) = single(value) {
        let imm = (value >> (hw * 16)) & 0xFFFF;
        return Ok(sf(rd) | 0x52800000 | hw << 21 | (imm as u32) << 5 | rz(rd)?);
    }
    if let Some(hw) = single(!value & all) {
        let imm = ((!value & all) >> (hw * 16)) & 0xFFFF;
        return Ok(sf(rd) | 0x12800000 | hw << 21 | (imm as u32) << 5 | rz(rd)?);
    }
    if let Some(fields) = bitmask(value, rd.wide) {
        return Ok(sf(rd) | 0x320003E0 | fields | rsp(rd)?);
    }
    Err(format!("{value:#x} can't be moved in one instruction"))
}

fn add_immediate(
    op: u32,
    s: u32,
    rd: Gp,
    rn: Gp,
    value: i64,
    rest: &[Operand],
) -> Result<u32, String> {
    same_width(&[rd, rn])?;
    let (mut op, mut value) = (op, value);
    if value < 0 {
        op ^= 1;
        value = value.checked_neg().ok_or("immediate out of range")?;
    }
    let (shift, imm) = match rest {
        [] if value < 4096 => (0, value),
        [] if value & 0xFFF == 0 && value >> 12 < 4096 => (1, value >> 12),
        [
            Operand::Shift {
                kind: 0,
                amount: 12,
            },
        ] => (1, value),
        [Operand::Shift { kind: 0, amount: 0 }] => (0, value),
        _ => return Err("immediate out of range".into()),
    };
    let rd = if s == 1 { rz(rd)? } else { rsp(rd)? };
    Ok(sf(rn)
        | op << 30
        | s << 29
        | 0x11000000
        | shift << 22
        | bits(imm, 12, "immediate")? << 10
        | rsp(rn)? << 5
        | rd)
}

fn shift_fields(rest: &[Operand], wide: bool, allow_ror: bool) -> Result<(u32, u32), String> {
    match rest {
        [] => Ok((0, 0)),
        [Operand::Shift { kind, amount }]
            if (*kind < 3 || allow_ror) && *amount < if wide { 64 } else { 32 } =>
        {
            Ok((*kind, *amount))
        }
        _ => Err("bad shift".into()),
    }
}

fn add_register(op: u32, s: u32, rd: Gp, rn: Gp, rm: Gp, rest: &[Operand]) -> Result<u32, String> {
    same_width(&[rd, rn, rm])?;
    let (kind, amount) = shift_fields(rest, rd.wide, false)?;
    Ok(sf(rd)
        | op << 30
        | s << 29
        | 0x0B000000
        | kind << 22
        | rz(rm)? << 16
        | amount << 10
        | rz(rn)? << 5
        | rz(rd)?)
}

fn logical_immediate(opc: u32, rd: Gp, rn: Gp, value: i64) -> Result<u32, String> {
    same_width(&[rd, rn])?;
    let fields = bitmask(value as u64, rd.wide)
        .ok_or_else(|| format!("{value:#x} is not a logical immediate"))?;
    let rd = if opc == 3 { rz(rd)? } else { rsp(rd)? };
    Ok(sf(rn) | opc << 29 | 0x12000000 | fields | rz(rn)? << 5 | rd)
}

fn logical_register(
    opc: u32,
    negate: u32,
    rd: Gp,
    rn: Gp,
    rm: Gp,
    rest: &[Operand],
) -> Result<u32, String> {
    same_width(&[rd, rn, rm])?;
    let (kind, amount) = shift_fields(rest, rd.wide, true)?;
    Ok(sf(rd)
        | opc << 29
        | 0x0A000000
        | kind << 22
        | negate << 21
        | rz(rm)? << 16
        | amount << 10
        | rz(rn)? << 5
        | rz(rd)?)
}

fn load_store(
    m: &str,
    rt: &Operand,
    base: Gp,
    offset: i64,
    writeback: bool,
    rest: &[Operand],
) -> Result<u32, String> {
    let load = m.starts_with("ld");
    // size, V and the opc of a load.
    let (size, v, opc_load) = match (m, rt) {
        ("ldrb" | "strb", Operand::R(r)) if !r.wide => (0, 0, 1),
        ("ldrh" | "strh", Operand::R(r)) if !r.wide => (1, 0, 1),
        ("ldr" | "str" | "ldur" | "stur", Operand::R(r)) => (2 | u32::from(r.wide), 0, 1),
        ("ldr" | "str" | "ldur" | "stur", Operand::Fp { size: 4, .. }) => (0, 1, 3),
        ("ldr" | "str" | "ldur" | "stur", Operand::Fp { size, .. }) => (*size, 1, 1),
        _ => return Err("bad register for a load or store".into()),
    };
    let opc = if load { opc_load } else { opc_load - 1 };
    let rt = match *rt {
        Operand::R(r) => rz(r)?,
        Operand::Fp { n, .. } => n,
        _ => unreachable!(),
    };
    let rn = rsp(base)?;
    let scale = if v == 1 && opc_load == 3 { 4 } else { size };
    let head = size << 30 | 0x38000000 | v << 26 | opc << 22;
    let unscaled = m.ends_with("ur");
    match rest {
        [] if writeback && !unscaled => {
            Ok(head | signed(offset, 9, "offset")? << 12 | 0b11 << 10 | rn << 5 | rt)
        }
        [Operand::Imm(post)] if !writeback && offset == 0 && !unscaled => {
            Ok(head | signed(*post, 9, "offset")? << 12 | 0b01 << 10 | rn << 5 | rt)
        }
        [] if !writeback => {
            let unit = 1i64 << scale;
            if !unscaled && offset >= 0 && offset % unit == 0 && offset / unit < 4096 {
                Ok(head | 1 << 24 | ((offset / unit) as u32) << 10 | rn << 5 | rt)
            } else {
                Ok(head | signed(offset, 9, "offset")? << 12 | rn << 5 | rt)
            }
        }
        _ => Err("bad addressing mode".into()),
    }
}

fn movi(n: u32, size: u32, q: bool, value: i64, rest: &[Operand]) -> Result<u32, String> {
    let shift = match rest {
        [] => 0,
        [Operand::Shift { kind: 0, amount }] => *amount,
        _ => return Err("bad shift".into()),
    };
    let (op, cmode, imm8) = match size {
        0 if shift == 0 => (0, 0b1110, bits(value, 8, "immediate")?),
        1 if shift == 0 || shift == 8 => {
            (0, 0b1000 | (shift / 8) << 1, bits(value, 8, "immediate")?)
        }
        2 if shift % 8 == 0 && shift < 32 => (0, (shift / 8) << 1, bits(value, 8, "immediate")?),
        3 if q && shift == 0 => {
            // Each byte of the 64-bit value is 0x00 or 0xFF.
            let value = value as u64;
            let mut imm8 = 0;
            for byte in 0..8 {
                match (value >> (byte * 8)) & 0xFF {
                    0 => {}
                    0xFF => imm8 |= 1 << byte,
                    _ => return Err("each byte must be 0 or 0xff".into()),
                }
            }
            (1, 0b1110, imm8)
        }
        _ => return Err("bad arrangement or shift".into()),
    };
    Ok(u32::from(q) << 30
        | op << 29
        | 0x0F000400
        | (imm8 >> 5) << 16
        | cmode << 12
        | (imm8 & 31) << 5
        | n)
}
