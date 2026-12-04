//! The command line: `siicl info`, with the others to come as they are ported from Python.

use std::ffi::OsString;
use std::fmt;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use siicl_dump::nup;

#[derive(Parser)]
#[command(
    name = "siicl",
    about = "Research tools toward a Switch 2 compatibility layer.",
    // As argparse: an option given again takes its last value, and a long option may be shortened
    // to any prefix that names only it.
    args_override_self = true,
    infer_long_args = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// list the files and metadata in a NUP container
    Info(InfoArgs),
}

#[derive(clap::Args)]
pub struct InfoArgs {
    pub file: PathBuf,
    /// also check every file of every content against its hash
    #[arg(long)]
    pub verify: bool,
    /// skip files larger than this many bytes when verifying (default 2 GiB)
    #[arg(
        long,
        default_value_t = i128::from(nup::DEFAULT_MAX_READ),
        allow_hyphen_values = true,
        value_parser = python_int
    )]
    pub verify_limit: i128,
}

/// An integer as Python's `int()` reads one: spaces around it, a sign, and single underscores
/// between digits.
fn python_int(text: &str) -> Result<i128, String> {
    let bad = || format!("invalid int value: '{text}'");
    let trimmed = text.trim();
    let digits = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return Err(bad());
    }
    trimmed.replace('_', "").parse().map_err(|_| bad())
}

/// What stops a command: printed as `siicl: <message>` with exit status 1.
#[derive(Debug)]
pub enum Error {
    Nup(nup::NupError),
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nup(err) => err.fmt(f),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl From<nup::NupError> for Error {
    fn from(err: nup::NupError) -> Self {
        Self::Nup(err)
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Run the command line `args` (the program's name first), writing to `out` and `err`, and return
/// the exit status: 0, 1 when a command fails, 2 for a command line it can't parse.
pub fn main(
    args: impl IntoIterator<Item = impl Into<OsString> + Clone>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(parse) => {
            let text = parse.render().to_string();
            let code = parse.exit_code();
            let _ = if code == 0 {
                out.write_all(text.as_bytes())
            } else {
                err.write_all(text.as_bytes())
            };
            return code;
        }
    };
    let mut out = BufWriter::new(out);
    let result = match &cli.command {
        Command::Info(args) => crate::info::run(args, &mut out),
    };
    let flushed = out.flush();
    match result.and(flushed.map_err(Error::from)) {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(err, "siicl: {error}");
            1
        }
    }
}
