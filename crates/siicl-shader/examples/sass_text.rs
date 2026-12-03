//! Prints the text of SASS instructions, one per input line, for checking the decoder against
//! the Python reference.
//!
//! Each line of standard input holds three hex numbers: the low and high 64-bit halves of an
//! instruction and its address, such as `0x00000000000079ab 0x000fea0003800000 0x10`. For each
//! line the program prints `Instruction::text`, or `"{type_name}: {message}"` when decoding
//! fails, the way Python prints `f"{type(err).__name__}: {err}"`.
//!
//! `cargo run -p siicl-shader --example sass_text < words.txt`

use std::io::{self, BufRead, BufWriter, Write};

use siicl_shader::sass;

/// A hex number, with or without its `0x` prefix.
fn hex(field: &str) -> u64 {
    let digits = field.strip_prefix("0x").unwrap_or(field);
    u64::from_str_radix(digits, 16).unwrap_or_else(|_| panic!("not a hex number: {field:?}"))
}

fn main() -> io::Result<()> {
    let stdin = io::stdin().lock();
    let mut out = BufWriter::new(io::stdout().lock());
    let mut text = String::new();
    for line in stdin.lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let (Some(lo), Some(hi), Some(address)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        text.clear();
        match sass::decode(hex(lo), hex(hi), hex(address) as u32) {
            Ok(ins) => ins.write_text(&mut text),
            Err(err) => text.push_str(&err.described()),
        }
        writeln!(out, "{text}")?;
    }
    out.flush()
}
