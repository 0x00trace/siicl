//! Checks the Rust translator against the Python reference on the cases that
//! `scripts/shader_check.py` writes from the shader programs of a dump.
//!
//! The folder, by default `shader-check` in siicl's cache folder as the script finds it
//! (`%LOCALAPPDATA%\siicl` on Windows, `$XDG_CACHE_HOME/siicl` or `~/.cache/siicl` elsewhere),
//! holds `manifest.tsv` with one case per line (`n`, call, program, options and Python's result),
//! the programs as `programs/<sha1>.bin` and Python's SPIR-V as `expected/<n>.spv`. For each case
//! the example makes the same call through this crate, writes the result as the same text, and
//! compares that text and the SPIR-V bytes with Python's. It prints the cases, matches and
//! mismatches of each call and in total, and the mismatches grouped by their first difference
//! (such as `not ported yet: translate`), and writes each mismatch's first difference to
//! `mismatches.tsv` in the folder.
//!
//! The options of a `compute` case are the program's own launch shape, `X,Y,Z SHARED REGISTERS`
//! (its workgroup size, its bytes of shared memory and its register count), which become the
//! `Launch` of `translate_compute`. A `compute-info` case adds the program's constants in hex, or
//! `-` for none, and the five fields become its `ComputeInfo`. A compute case without such options
//! stops the check: the manifest is from an older script. The options of a `graphics` case are the
//! program's constant data in hex, the jump tables the runtime passes to a program with `BRX`, or `-`
//! for none. A `graphics` call that ends in `unsigned=N,...` samples the texture bindings N, ... as
//! unsigned integers.
//!
//! ```text
//! cargo run --release --example shader_check -- [DIR] [--call NAME] [--only N] [--validate] [--write]
//! ```
//!
//! - `--call NAME`: only the cases of one call: `graphics`, `compute`, `compute-info` or `scaled`,
//!   or a whole call such as `graphics vertex 0x05`.
//! - `--only N`: only case N, with both results and the first SPIR-V word that differs. It writes
//!   no `mismatches.tsv`.
//! - `--validate`: run `spirv-val --target-env vulkan1.2` on the Rust SPIR-V of each case where
//!   Python has SPIR-V too, and count the failures.
//! - `--write`: save the Rust SPIR-V of each mismatch as `rust/<n>.spv` in the folder, and remove
//!   the one an earlier run saved for a case that has none now.
//!
//! It exits with 1 when a case differs or a Rust module is invalid, and with 2 when it can't run,
//! when `spirv-val` can't run for `--validate`, when it selects no case, or when the manifest changes
//! during the check. It writes no file
//! through a link.
//!
//! What it reads and writes is taken from a game dump, so it refuses a folder inside the
//! repository.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{self, BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};

use siicl_shader::nvshader::ComputeInfo;
use siicl_shader::program::{self, Launch, Shader};
use siicl_shader::spirv::Op;
use siicl_shader::translate::{self, Binding, DEFAULT_STEP_LIMIT, Translation};

const USAGE: &str = "usage: shader_check [DIR] [--call NAME] [--only N] [--validate] [--write]";

/// The calls of the manifest, in the order the summary lists them.
const CALLS: [&str; 4] = ["graphics", "compute", "compute-info", "scaled"];

/// How many groups of mismatches the summary lists.
const GROUPS_SHOWN: usize = 40;

/// SPIR-V words before the first instruction.
const HEADER_WORDS: usize = 5;

/// The command line.
struct Options {
    dir: PathBuf,
    call: Option<String>,
    only: Option<u64>,
    validate: bool,
    write: bool,
}

fn options() -> Result<Options, String> {
    let mut dir = None;
    let mut call = None;
    let mut only = None;
    let mut validate = false;
    let mut write = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--call" => call = Some(args.next().ok_or("--call needs a call name")?),
            "--only" => {
                let n = args.next().and_then(|n| n.parse().ok());
                only = Some(n.ok_or("--only needs a case number")?);
            }
            "--validate" => validate = true,
            "--write" => write = true,
            "-h" | "--help" => return Err(USAGE.to_owned()),
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ if dir.is_none() => dir = Some(PathBuf::from(arg)),
            _ => return Err(USAGE.to_owned()),
        }
    }
    let dir = match dir {
        Some(dir) => dir,
        None => cache_dir()?.join("shader-check"),
    };
    Ok(Options {
        dir: outside_repo(&dir)?,
        call,
        only,
        validate,
        write,
    })
}

/// siicl's cache folder, as `paths.cache_dir()` finds it: `%LOCALAPPDATA%\siicl` on Windows,
/// `$XDG_CACHE_HOME/siicl` or `~/.cache/siicl` elsewhere.
fn cache_dir() -> Result<PathBuf, String> {
    let (var, under) = if cfg!(windows) {
        ("LOCALAPPDATA", ["AppData", "Local"].as_slice())
    } else {
        ("XDG_CACHE_HOME", [".cache"].as_slice())
    };
    let base = match env::var_os(var).filter(|v| !v.is_empty()) {
        Some(base) => PathBuf::from(base),
        None => {
            // Python's Path.home(): HOME or USERPROFILE, else the account's own home folder.
            let home = env::home_dir().ok_or(format!(
                "{var} is not set and there is no home folder: name the folder"
            ))?;
            under.iter().fold(home, |path, part| path.join(part))
        }
    };
    Ok(base.join("siicl"))
}

/// Whether `folder` is a SIICL source tree, a clone, worktree or copy (`paths.is_checkout`). One
/// with a pyproject.toml it can't read counts, so that output stays out of a folder it can't tell.
fn is_checkout(folder: &Path) -> bool {
    match fs::read(folder.join("pyproject.toml")) {
        Ok(pyproject) => String::from_utf8_lossy(&pyproject).contains("name = \"siicl\""),
        Err(err) => !matches!(
            err.kind(),
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
        ),
    }
}

/// The folder, resolved, unless it is inside a SIICL checkout (`paths.ensure_outside_repo`): the one
/// this example is built from, or any other, such as the main checkout around a worktree.
fn outside_repo(dir: &Path) -> Result<PathBuf, String> {
    let resolved = fs::canonicalize(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    if let Some(root) = resolved.ancestors().find(|folder| is_checkout(folder)) {
        return Err(format!(
            "{} is inside the SIICL repository ({}). Output from a game dump must stay outside \
             the repository; choose another folder.",
            resolved.display(),
            root.display()
        ));
    }
    Ok(resolved)
}

/// One line of the manifest.
struct Case<'a> {
    n: u64,
    call: &'a str,
    program: &'a str,
    options: &'a str,
    expected: &'a str,
}

impl<'a> Case<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let mut fields = line.splitn(5, '\t');
        Some(Self {
            n: fields.next()?.parse().ok()?,
            call: fields.next()?,
            program: fields.next()?,
            options: fields.next()?,
            expected: fields.next()?,
        })
    }

    /// The call's name without its arguments, as the summary counts it.
    fn name(&self) -> &'a str {
        self.call.split(' ').next().unwrap_or_default()
    }
}

/// What the Rust side gives for a case: the result as text and the SPIR-V, if any.
struct Outcome {
    text: String,
    spirv: Option<Vec<u8>>,
}

/// `escape` of the Python script.
fn escape(text: &str, out: &mut String) {
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
}

fn error(text: &str) -> Outcome {
    let mut out = String::from("error=");
    escape(text, &mut out);
    Outcome {
        text: out,
        spirv: None,
    }
}

/// `bindings=...` as `binding_text` of the Python script writes each binding.
fn bindings(bindings: &[Binding], out: &mut String) {
    out.push_str("bindings=");
    for (i, b) in bindings.iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        let _ = write!(
            out,
            "{}:{}:{}:{},{}:{}:{}:{}:{}:{}:{}",
            b.binding,
            b.kind,
            b.bank,
            b.handle.0,
            b.handle.1,
            b.dim,
            b.channels,
            b.offset,
            b.offset2,
            u8::from(b.arrayed),
            u8::from(b.shadow)
        );
    }
}

/// A comma-separated list of numbers.
fn numbers<T: std::fmt::Display>(items: &[T], out: &mut String) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{item}");
    }
}

fn shader(shader: Shader) -> Outcome {
    if !shader.error.is_empty() {
        return error(&shader.error);
    }
    let mut text = String::new();
    bindings(&shader.bindings, &mut text);
    text.push_str(" inputs=");
    numbers(&shader.inputs, &mut text);
    text.push_str(" targets=");
    numbers(&shader.targets, &mut text);
    let _ = write!(
        text,
        " textures={} clips={}",
        u8::from(shader.textures),
        u8::from(shader.clips)
    );
    Outcome {
        text,
        spirv: (!shader.spirv.is_empty()).then_some(shader.spirv),
    }
}

fn translation(tr: Translation) -> Outcome {
    let mut text = String::new();
    bindings(&tr.bindings, &mut text);
    let [x, y, z] = tr.local_size;
    let _ = write!(text, " local_size={x},{y},{z}");
    Outcome {
        text,
        spirv: Some(tr.spirv),
    }
}

/// The words of a SPIR-V module; a partial last word is left out.
fn words(module: &[u8]) -> impl Iterator<Item = u32> + '_ {
    module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
}

/// The instructions of a module after its header: each one's opcode and words, operands after
/// the first.
fn instructions(module: &[u32]) -> impl Iterator<Item = (u32, usize, &[u32])> + '_ {
    let mut at = HEADER_WORDS;
    std::iter::from_fn(move || {
        let first = *module.get(at)?;
        let count = (first >> 16) as usize;
        if count == 0 || at + count > module.len() {
            return None;
        }
        let item = (first & 0xFFFF, at, &module[at + 1..at + count]);
        at += count;
        Some(item)
    })
}

/// A compute program's launch shape as the options of its case give it: `X,Y,Z SHARED REGISTERS`,
/// its workgroup size, its bytes of shared memory and its register count.
struct Shape {
    local_size: [u32; 3],
    shared_size: u32,
    registers: u32,
}

impl Shape {
    /// The shape at the start of `options`, and the rest of them; None unless they start with one.
    fn parse(options: &str) -> Option<(Self, std::str::Split<'_, char>)> {
        let mut fields = options.split(' ');
        let mut size = fields.next()?.split(',').map(|n| n.parse::<u32>().ok());
        let local_size = [size.next()??, size.next()??, size.next()??];
        if size.next().is_some() {
            return None;
        }
        let shared_size = fields.next()?.parse().ok()?;
        let registers = fields.next()?.parse().ok()?;
        let shape = Self {
            local_size,
            shared_size,
            registers,
        };
        Some((shape, fields))
    }
}

/// The bytes a hex string gives, as `bytes.fromhex` of Python's `bytes.hex()`; "-" is none.
fn hex_bytes(text: &str) -> Option<Vec<u8>> {
    if text == "-" {
        return Some(Vec::new());
    }
    let (pairs, rest) = text.as_bytes().as_chunks::<2>();
    if !rest.is_empty() {
        return None;
    }
    pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
        .collect()
}

/// The message for a case whose options aren't what its call needs.
fn bad_options(case: &Case, needs: &str) -> String {
    format!(
        "case {}: the options of a {} case are {needs}, not {:?}; write the cases again with \
         scripts/shader_check.py",
        case.n, case.call, case.options
    )
}

/// Make a case's call through this crate; an error when its options don't fit the call.
fn run(case: &Case, code: &[u8]) -> Result<Outcome, String> {
    let mut args = case.call.split(' ').skip(1);
    Ok(match case.name() {
        "graphics" => {
            let kind = args.next().unwrap_or_default();
            let clip = args
                .next()
                .and_then(|c| u32::from_str_radix(c.trim_start_matches("0x"), 16).ok())
                .unwrap_or(0xFF);
            let constants = hex_bytes(case.options)
                .ok_or_else(|| bad_options(case, "the program's constant data in hex, or `-`"))?;
            let unsigned = match args.next() {
                None => Vec::new(),
                Some(arg) => arg
                    .strip_prefix("unsigned=")
                    .and_then(|list| list.split(',').map(|n| n.parse().ok()).collect())
                    .ok_or_else(|| {
                        format!(
                            "case {}: {arg:?} is not `unsigned=N,...`; write the cases again with \
                             scripts/shader_check.py",
                            case.n
                        )
                    })?,
            };
            match program::translate_program(code, kind, clip, &constants, &unsigned) {
                Ok(result) => shader(result),
                // Python raises here, and the script would stop: no manifest has such a line.
                Err(err) => Outcome {
                    text: format!("raised {}", err.described()),
                    spirv: None,
                },
            }
        }
        "compute" => {
            let shape = Shape::parse(case.options)
                .filter(|(_, rest)| rest.clone().next().is_none())
                .map(|(shape, _)| shape)
                .ok_or_else(|| bad_options(case, "`X,Y,Z SHARED REGISTERS`"))?;
            let launch = Launch {
                block: shape.local_size,
                shared_size: shape.shared_size,
                registers: shape.registers,
            };
            match program::translate_compute(code, &launch) {
                Ok(tr) => translation(tr),
                Err(reason) => error(&reason),
            }
        }
        "compute-info" => {
            let parsed = Shape::parse(case.options).and_then(|(shape, mut rest)| {
                let constants = hex_bytes(rest.next()?)?;
                rest.next().is_none().then_some((shape, constants))
            });
            let (shape, constants) =
                parsed.ok_or_else(|| bad_options(case, "`X,Y,Z SHARED REGISTERS HEX`"))?;
            let info = ComputeInfo {
                local_size: shape.local_size,
                shared_size: shape.shared_size,
                registers: shape.registers,
                constants: &constants,
            };
            let result = program::decode_all(code).and_then(|instructions| {
                translate::translate(&instructions, &info, DEFAULT_STEP_LIMIT, false)
            });
            match result {
                Ok(tr) => translation(tr),
                Err(err) => error(&err.described()),
            }
        }
        "scaled" => Outcome {
            text: match program::scaled_copy_shape(code) {
                Some(copy) => {
                    let (bank, offset, offset2) = copy.texture;
                    let (surface_bank, word) = copy.surface;
                    format!("texture={bank},{offset},{offset2} surface={surface_bank},{word}")
                }
                None => "none".to_owned(),
            },
            spirv: None,
        },
        _ => Outcome {
            text: format!("no such call: {}", case.call),
            spirv: None,
        },
    })
}

/// An error message for grouping: its first and last parts, with each number written as #.
fn error_kind(message: &str) -> String {
    let first = message.split(": ").next().unwrap_or_default();
    let last = message.rsplit(": ").next().unwrap_or_default();
    let mut out = String::with_capacity(first.len() + last.len() + 2);
    for part in [first, last] {
        if !out.is_empty() {
            if first == last {
                break;
            }
            out.push_str(": ");
        }
        let mut in_number = false;
        let mut chars = part.chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_ascii_digit() {
                if !in_number {
                    out.push('#');
                }
                in_number = true;
                if c == '0' && chars.peek() == Some(&'x') {
                    chars.next();
                }
            } else if !(in_number && c.is_ascii_hexdigit()) {
                in_number = false;
                out.push(c);
            }
        }
    }
    out
}

/// The opcode's SPIR-V name, or its number.
fn op_name(op: u32) -> String {
    Op::ALL
        .iter()
        .find(|(_, o)| *o as u32 == op)
        .map_or_else(|| format!("op {op}"), |(name, _)| (*name).to_owned())
}

/// The first word where two modules differ, with both words (None past the end of one).
fn first_word_difference(
    python: &[u32],
    rust: &[u32],
) -> Option<(usize, Option<u32>, Option<u32>)> {
    let len = python.len().max(rust.len());
    (0..len)
        .find(|&i| python.get(i) != rust.get(i))
        .map(|i| (i, python.get(i).copied(), rust.get(i).copied()))
}

/// How a case's Rust result differs from Python's first: a group to count it under and the
/// details, or None when they are the same.
fn first_difference(
    rust: &Outcome,
    python_text: &str,
    python_spirv: Option<&[u8]>,
) -> Option<(String, String)> {
    if rust.text == python_text && rust.spirv.as_deref() == python_spirv {
        return None;
    }
    if let Some(at) = rust.text.find("not ported yet: ") {
        let rest = &rust.text[at + "not ported yet: ".len()..];
        let name = rest
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .next()
            .unwrap_or_default();
        return Some((format!("not ported yet: {name}"), rust.text.clone()));
    }
    if rust.text != python_text {
        let r = rust.text.strip_prefix("error=");
        let p = python_text.strip_prefix("error=");
        return Some(match (r, p) {
            _ if rust.text.starts_with("raised ") => (
                format!("rust raised: {}", error_kind(&rust.text["raised ".len()..])),
                rust.text.clone(),
            ),
            (Some(r), Some(p)) => (
                format!("errors differ: python {}", error_kind(p)),
                format!("python {p} | rust {r}"),
            ),
            (Some(r), None) => (format!("rust error: {}", error_kind(r)), r.to_owned()),
            (None, Some(p)) => (format!("python error: {}", error_kind(p)), p.to_owned()),
            (None, None) => {
                let mut python = python_text.split(' ');
                let mut ours = rust.text.split(' ');
                loop {
                    let (a, b) = (python.next(), ours.next());
                    if a != b {
                        let field = a.or(b).unwrap_or_default();
                        let name = field.split('=').next().unwrap_or_default();
                        break (
                            format!("{name} differ"),
                            format!("python {} | rust {}", a.unwrap_or("-"), b.unwrap_or("-")),
                        );
                    }
                }
            }
        });
    }
    let (python, ours) = match (python_spirv, rust.spirv.as_deref()) {
        (Some(p), Some(r)) => (p, r),
        (Some(_), None) => return Some(("spirv: only python has one".to_owned(), String::new())),
        (None, _) => return Some(("spirv: only rust has one".to_owned(), String::new())),
    };
    let (python_bytes, ours_bytes) = (python, ours);
    let python: Vec<u32> = words(python_bytes).collect();
    let ours: Vec<u32> = words(ours_bytes).collect();
    let Some((i, p, r)) = first_word_difference(&python, &ours) else {
        // The words agree, so the bytes differ after the last whole word.
        return Some((
            "spirv: length".to_owned(),
            format!(
                "python {} bytes, rust {} bytes",
                python_bytes.len(),
                ours_bytes.len()
            ),
        ));
    };
    let detail = format!("word {i}: python {p:#010x?} rust {r:#010x?}");
    let group = if i < HEADER_WORDS {
        format!("spirv: header word {i}")
    } else if p.is_none() || r.is_none() {
        "spirv: length".to_owned()
    } else {
        let op = instructions(&python)
            .find(|(_, at, operands)| i < at + 1 + operands.len())
            .map_or_else(|| "?".to_owned(), |(op, _, _)| op_name(op));
        format!("spirv: in {op}")
    };
    Some((group, detail))
}

/// The output of `spirv-val` for a module, or None when it is valid.
fn validate_one(module: &[u8]) -> io::Result<Option<String>> {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child.stdin.take().expect("piped").write_all(module)?;
    let output = child.wait_with_output()?;
    if output.status.success() {
        return Ok(None);
    }
    let mut text = String::from_utf8_lossy(&output.stderr).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stdout));
    Ok(Some(text))
}

/// Counts for one call.
#[derive(Default)]
struct Tally {
    cases: u64,
    matches: u64,
}

/// Check the cases; true when every one matches and, with `--validate`, every module is valid.
fn check(options: &Options) -> Result<bool, String> {
    let dir = &options.dir;
    let manifest_path = dir.join("manifest.tsv");
    let manifest = fs::read_to_string(&manifest_path)
        .map_err(|err| format!("{}: {err}", manifest_path.display()))?;
    let mut programs: HashMap<&str, Vec<u8>> = HashMap::new();
    let mut tallies: BTreeMap<&str, Tally> = BTreeMap::new();
    let mut groups: HashMap<String, (u64, u64)> = HashMap::new();
    let mut mismatches = String::new();
    let (mut validated, mut invalid) = (0u64, Vec::new());
    let mut out = BufWriter::new(io::stdout().lock());
    if options.write {
        let rust_dir = dir.join("rust");
        fs::create_dir_all(&rust_dir).map_err(|err| format!("{}: {err}", rust_dir.display()))?;
        if is_link(&rust_dir) {
            return Err(format!(
                "{} is a link; the check writes only to a folder of its own",
                rust_dir.display()
            ));
        }
        outside_repo(&rust_dir)?;
    }
    for line in manifest.lines() {
        let Some(case) = Case::parse(line) else {
            return Err(format!("not a manifest line: {line:?}"));
        };
        if options.only.is_some_and(|n| n != case.n)
            || options
                .call
                .as_deref()
                .is_some_and(|call| call != case.name() && call != case.call)
        {
            continue;
        }
        if !programs.contains_key(case.program) {
            let path = dir.join("programs").join(case.program);
            let bytes = fs::read(&path).map_err(|err| format!("{}: {err}", path.display()))?;
            programs.insert(case.program, bytes);
        }
        let code = &programs[case.program];
        let expected_path = dir.join("expected").join(format!("{}.spv", case.n));
        let expected_spirv = match fs::read(&expected_path) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("{}: {err}", expected_path.display())),
        };
        let rust = run(&case, code)?;
        let difference = first_difference(&rust, case.expected, expected_spirv.as_deref());

        let tally = tallies.entry(case.name()).or_default();
        tally.cases += 1;
        if let Some((group, detail)) = &difference {
            let entry = groups.entry(group.clone()).or_insert((0, case.n));
            entry.0 += 1;
            let _ = write!(mismatches, "{}\t{}\t{group}\t", case.n, case.call);
            escape(detail, &mut mismatches);
            mismatches.push('\n');
        } else {
            tally.matches += 1;
        }
        if options.write {
            // A module of an earlier run would pass for this one's.
            let path = dir.join("rust").join(format!("{}.spv", case.n));
            match (&difference, &rust.spirv) {
                (Some(_), Some(spirv)) => write_file(&path, spirv)?,
                _ => match fs::remove_file(&path) {
                    Err(err) if err.kind() != io::ErrorKind::NotFound => {
                        return Err(format!("{}: {err}", path.display()));
                    }
                    _ => {}
                },
            }
        }
        if options.validate
            && expected_spirv.is_some()
            && let Some(spirv) = &rust.spirv
        {
            match validate_one(spirv) {
                Ok(None) => validated += 1,
                Ok(Some(text)) => {
                    validated += 1;
                    invalid.push((case.n, text));
                }
                Err(err) => return Err(format!("spirv-val could not run: {err}")),
            }
        }
        if options.only.is_some() {
            show(
                &mut out,
                &case,
                &rust,
                expected_spirv.as_deref(),
                difference.as_ref(),
            );
        }
    }
    // A check of no cases would pass while comparing nothing.
    if tallies.is_empty() {
        return Err(match (options.only, &options.call) {
            (Some(n), Some(call)) => format!("no case {n} of call {call}"),
            (Some(n), None) => format!("no case {n}"),
            (None, Some(call)) => format!("no case of call {call}"),
            (None, None) => "the manifest has no cases".to_owned(),
        });
    }
    // An export into the folder during the check pairs this manifest with modules of another.
    if fs::read_to_string(&manifest_path).ok().as_deref() != Some(manifest.as_str()) {
        return Err(format!(
            "{} changed during the check: run it again",
            manifest_path.display()
        ));
    }
    summary(&mut out, &tallies, &groups);
    if options.validate {
        let _ = writeln!(
            out,
            "\nspirv-val: {validated} Rust modules checked, {} invalid",
            invalid.len()
        );
        for (n, text) in invalid.iter().take(GROUPS_SHOWN) {
            let first = text.lines().next().unwrap_or_default();
            let _ = writeln!(out, "  case {n}: {first}");
        }
    }
    if options.only.is_none() {
        let path = dir.join("mismatches.tsv");
        write_file(&path, mismatches.as_bytes())?;
        let _ = writeln!(out, "\nfirst differences: {}", path.display());
    }
    out.flush().map_err(|err| err.to_string())?;
    Ok(groups.is_empty() && invalid.is_empty())
}

/// Whether `path` is a symbolic link, or a junction on Windows (`paths.is_link`).
fn is_link(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
}

/// Write `data` as the file `path` without following a link there (`paths.write_file`): the bytes
/// go to a new file in the same folder, which then takes the name, so a link at `path` is replaced
/// rather than written through.
fn write_file(path: &Path, data: &[u8]) -> Result<(), String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let result = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .and_then(|mut file| file.write_all(data))
        .and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(|err| format!("{}: {err}", path.display()))
}

/// Both results of the case of `--only`, and where they first differ.
fn show(
    out: &mut impl io::Write,
    case: &Case,
    rust: &Outcome,
    python_spirv: Option<&[u8]>,
    difference: Option<&(String, String)>,
) {
    let size = |spirv: Option<&[u8]>| match spirv {
        Some(spirv) => format!("{} words", spirv.len() / 4),
        None => "none".to_owned(),
    };
    let _ = writeln!(
        out,
        "case {}: {} {} options {}",
        case.n, case.call, case.program, case.options
    );
    let _ = writeln!(out, "python: {}", case.expected);
    let _ = writeln!(out, "rust:   {}", rust.text);
    let _ = writeln!(
        out,
        "SPIR-V: python {}, rust {}",
        size(python_spirv),
        size(rust.spirv.as_deref())
    );
    if let (Some(p), Some(r)) = (python_spirv, rust.spirv.as_deref()) {
        let p: Vec<u32> = words(p).collect();
        let r: Vec<u32> = words(r).collect();
        if let Some((i, a, b)) = first_word_difference(&p, &r) {
            let _ = writeln!(
                out,
                "first differing word {i}: python {a:#010x?}, rust {b:#010x?}"
            );
        }
    }
    match difference {
        Some((group, detail)) => {
            let _ = writeln!(out, "first difference: {group}: {detail}\n");
        }
        None => {
            let _ = writeln!(out, "match\n");
        }
    }
}

fn summary(
    out: &mut impl io::Write,
    tallies: &BTreeMap<&str, Tally>,
    groups: &HashMap<String, (u64, u64)>,
) {
    let _ = writeln!(
        out,
        "{:<14}{:>8}{:>8}{:>10}",
        "call", "cases", "match", "mismatch"
    );
    let ordered = CALLS
        .iter()
        .filter_map(|call| tallies.get_key_value(call))
        .chain(tallies.iter().filter(|(call, _)| !CALLS.contains(call)));
    let mut total = Tally::default();
    for (call, tally) in ordered {
        let _ = writeln!(
            out,
            "{call:<14}{:>8}{:>8}{:>10}",
            tally.cases,
            tally.matches,
            tally.cases - tally.matches
        );
        total.cases += tally.cases;
        total.matches += tally.matches;
    }
    let _ = writeln!(
        out,
        "{:<14}{:>8}{:>8}{:>10}",
        "total",
        total.cases,
        total.matches,
        total.cases - total.matches
    );
    if groups.is_empty() {
        return;
    }
    let mut sorted: Vec<_> = groups.iter().collect();
    sorted.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(b.0)));
    let _ = writeln!(
        out,
        "\nmismatches by first difference (count, first case, group):"
    );
    for (group, (count, first)) in sorted.iter().take(GROUPS_SHOWN) {
        let _ = writeln!(out, "{count:>8}  {first:>6}  {group}");
    }
    if sorted.len() > GROUPS_SHOWN {
        let _ = writeln!(out, "  and {} more groups", sorted.len() - GROUPS_SHOWN);
    }
}

fn main() -> ExitCode {
    let result = options().and_then(|options| check(&options));
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}
