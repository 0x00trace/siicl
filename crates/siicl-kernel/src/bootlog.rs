//! The boot log: where the modules and the main thread were placed, then a line for each thing the
//! threads do, which a run of the same line from the same thread writes once and then counts. A
//! port of the reference's `siicl.boot.write_setup` and `siicl.kernel.Process.trace`; see
//! docs/boot.md.

use std::io::{self, Write};

use siicl_host::pyfmt;

use crate::addrspace::perm_text;
use crate::kernel::Kernel;

/// The CPU backend the log names: siicl runs guest code on dynarmic only.
pub const CPU_BACKEND: &str = "dynarmic";

/// Write where the modules, the memory and the main thread are, and the backends.
pub fn write_setup(kernel: &Kernel, gpu: &str, log: &mut dyn Write) -> io::Result<()> {
    writeln!(log, "modules:")?;
    for m in &kernel.modules {
        let id: String = m.module_id.iter().map(|b| format!("{b:02x}")).collect();
        writeln!(
            log,
            "  {:<8} {:#012x}-{:#012x}  module id {id}",
            m.name,
            m.base,
            m.end()
        )?;
    }
    writeln!(log, "memory:")?;
    for b in kernel.space.blocks() {
        writeln!(
            log,
            "  {:#012x}-{:#012x} {} {:<12} {}",
            b.start,
            b.end(),
            perm_text(b.perm),
            b.state.name(),
            b.name
        )?;
    }
    let t = &kernel.threads[kernel.main_thread.0];
    writeln!(
        log,
        "main thread: handle {:#x}, entry {}, stack top {:#x}, thread-local storage {:#x}, priority {}, core {}",
        t.handle,
        kernel.describe_address(t.entry),
        t.stack_top,
        t.tls,
        t.priority,
        t.core
    )?;
    writeln!(log, "CPU backend: {CPU_BACKEND}")?;
    writeln!(log, "GPU backend: {gpu}")?;
    // dynarmic answers reads of the system counter itself, so no code is patched to read it.
    writeln!(log, "system counter reads: answered by the CPU backend")
}

/// The lines a run writes, each after the guest time and the thread's number. A run of the same
/// line from the same thread is written once, then counted. Nothing else writes to the writer
/// while the log has it, so a count always follows its line.
///
/// A write that fails is kept and ends the log's writing; [`BootLog::finish`] returns it. Call
/// `finish` on every path, a run that fails too: the reference writes the last line's count in a
/// `finally`.
pub struct BootLog<W: Write> {
    out: W,
    last: Option<(usize, String)>,
    repeats: u64,
    error: Option<io::Error>,
}

impl<W: Write> BootLog<W> {
    pub fn new(out: W) -> Self {
        BootLog {
            out,
            last: None,
            repeats: 0,
            error: None,
        }
    }

    fn emit(&mut self, args: std::fmt::Arguments<'_>) {
        if self.error.is_none()
            && let Err(err) = self.out.write_fmt(args)
        {
            self.error = Some(err);
        }
    }

    /// Log a line from thread number at the given guest time.
    pub fn trace(&mut self, seconds: f64, thread: usize, text: &str) {
        if self
            .last
            .as_ref()
            .is_some_and(|(t, last)| *t == thread && last == text)
        {
            self.repeats += 1;
            return;
        }
        self.flush_repeats(seconds);
        self.emit(format_args!(
            "{:>11} t{thread:<2} {text}\n",
            pyfmt::fixed(seconds, 6)
        ));
        self.last = Some((thread, text.to_string()));
    }

    /// Write how many more times the last line came, if it came again, as of the given guest time.
    pub fn flush_repeats(&mut self, seconds: f64) {
        if self.repeats > 0
            && let Some((thread, _)) = self.last
        {
            let more = pyfmt::commas(self.repeats);
            self.emit(format_args!(
                "{:>11} t{thread:<2} (the line above {more} more times)\n",
                pyfmt::fixed(seconds, 6)
            ));
        }
        self.repeats = 0;
    }

    /// End the run's lines at the given guest time: write the count of the last line, as the
    /// reference does when a run returns, flush the writer and return it for the lines that end the
    /// log, or return the first write that failed.
    pub fn finish(mut self, seconds: f64) -> io::Result<W> {
        self.flush_repeats(seconds);
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        self.out.flush()?;
        Ok(self.out)
    }
}
