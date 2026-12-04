//! `siicl info`: the files and metadata of a NUP container, and with `--verify` the hash of every
//! file of every content.

use std::collections::HashSet;
use std::io::Write;

use siicl_dump::nup::{self, NupReader};
use siicl_host::pyfmt::commas;

use crate::cli::{Error, InfoArgs};

pub fn run(args: &InfoArgs, out: &mut dyn Write) -> Result<(), Error> {
    let mut r = NupReader::open(&args.file)?;
    let i = r.info.clone();
    writeln!(
        out,
        "NUP version {}, title ID {:016X}",
        i.version, i.title_id
    )?;
    writeln!(
        out,
        "File size {} bytes; table of contents hash checked",
        commas(i.file_size)
    )?;
    let unknown: Vec<String> = i
        .unknown
        .iter()
        .map(|(k, v)| format!("{k}={v:#x}"))
        .collect();
    writeln!(out, "Unknown fields: {}", unknown.join(", "))?;
    writeln!(out)?;
    writeln!(out, "Contents:")?;
    let current = i.current_index();
    for (n, c) in i.contents.iter().enumerate() {
        let runs = if n == current { ", runs" } else { "" };
        writeln!(
            out,
            "  program {:016X}, version {:#x}, kind {:#x}, {} files{runs}",
            c.program_id,
            c.version,
            c.kind,
            commas(c.files.len() as u64)
        )?;
    }
    writeln!(out)?;
    writeln!(out, "Files of the content that runs:")?;
    writeln!(
        out,
        "{:<34} {:>16} {:>16} Compression",
        "Path", "Size", "Stored"
    )?;
    for e in i.files() {
        writeln!(
            out,
            "{:<34} {:>16} {:>16} {}",
            e.path,
            commas(e.size),
            commas(e.stored_size),
            nup::compression_name(e.compression)
        )?;
    }
    writeln!(out)?;
    writeln!(out, "Metadata records of the content that runs:")?;
    for rec in r.metadata()? {
        writeln!(
            out,
            "  kind {} ({}): {} bytes",
            rec.kind,
            rec.description(),
            commas(rec.data.len() as u64)
        )?;
    }
    if args.verify {
        writeln!(out)?;
        let limit = args.verify_limit;
        // Contents share the stored data of files they have in common.
        let mut checked = HashSet::new();
        for c in &i.contents {
            let label = if i.contents.len() > 1 {
                format!("version {:#x}: ", c.version)
            } else {
                String::new()
            };
            for e in &c.files {
                let key = (e.offset, e.stored_size, e.size, e.compression, e.sha256);
                if checked.contains(&key) {
                    continue;
                }
                if i128::from(e.size) > limit {
                    writeln!(
                        out,
                        "  skipped {label}{} ({} bytes, over --verify-limit)",
                        e.path,
                        commas(e.size)
                    )?;
                    continue;
                }
                // A negative limit skipped every file above, and one past u64 holds them all.
                r.verify(e, u64::try_from(limit).unwrap_or(u64::MAX))
                    .map_err(|err| err.prefixed(&label))?;
                checked.insert(key);
                writeln!(out, "  {label}{}: hash matches", e.path)?;
            }
        }
    }
    Ok(())
}
