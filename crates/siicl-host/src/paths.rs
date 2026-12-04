//! Where siicl writes its output, the guard that keeps it out of the repository, and files written
//! whole without following a link.

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// An output folder inside a SIICL checkout, which the tools refuse (see CLAUDE.md).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputPathError {
    pub path: PathBuf,
    pub root: PathBuf,
}

impl fmt::Display for OutputPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} is inside the SIICL repository ({}). Output from a game dump must stay outside the \
             repository; choose another folder.",
            self.path.display(),
            self.root.display()
        )
    }
}

impl std::error::Error for OutputPathError {}

/// Whether `folder` is a SIICL source tree, a clone, worktree or copy: its pyproject.toml names
/// siicl. One it has but can't read counts, so that output stays out of a folder it can't tell.
pub fn is_checkout(folder: &Path) -> bool {
    match fs::read(folder.join("pyproject.toml")) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).contains("name = \"siicl\""),
        Err(err) => !matches!(
            err.kind(),
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
        ),
    }
}

/// The nearest folder around `path`, or `path` itself, that is a SIICL checkout.
pub fn checkout_around(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|folder| is_checkout(folder))
        .map(Path::to_path_buf)
}

/// The SIICL source checkout this program runs from, if any: the one around its executable, as
/// `target/release/siicl` is.
pub fn project_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    checkout_around(&resolve(&exe))
}

/// %LOCALAPPDATA%\\siicl on Windows, $XDG_CACHE_HOME/siicl or ~/.cache/siicl elsewhere.
pub fn cache_dir() -> PathBuf {
    cache_dir_for(
        cfg!(windows),
        |name| std::env::var_os(name),
        std::env::home_dir().unwrap_or_default(),
    )
}

/// [`cache_dir`] for the platform `windows` names, with the environment `env` reads and the home
/// folder `home`. An empty variable counts as unset.
pub fn cache_dir_for(
    windows: bool,
    env: impl Fn(&str) -> Option<OsString>,
    home: PathBuf,
) -> PathBuf {
    let var = |name: &str| {
        env(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    let base = if windows {
        var("LOCALAPPDATA").unwrap_or_else(|| home.join("AppData").join("Local"))
    } else {
        var("XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache"))
    };
    base.join("siicl")
}

/// `path` with a leading `~` replaced by the home folder, made absolute, with each link in the
/// part of it that exists followed, and `.` and `..` taken out, as Python's
/// `Path.expanduser().resolve()` does.
pub fn resolve(path: &Path) -> PathBuf {
    // Python's Path("") is ".".
    let path = if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    };
    let mut components = path.components();
    let expanded = match components.next() {
        Some(Component::Normal(first)) if first == "~" => std::env::home_dir()
            .unwrap_or_default()
            .join(components.as_path()),
        _ => path.to_path_buf(),
    };
    let absolute = std::path::absolute(&expanded).unwrap_or(expanded);
    plain(realpath(&absolute, 0))
}

/// `path` without its verbatim prefix (`\\\\?\\` or `\\\\?\\UNC\\`) on Windows, as written by hand, or
/// `None` when it has none. The names stay as they are, Unicode or not.
#[cfg(windows)]
fn strip_verbatim(path: &Path) -> Option<PathBuf> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::Prefix;
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    let plain: Vec<u16> = match path.components().next() {
        Some(Component::Prefix(p)) => match p.kind() {
            Prefix::VerbatimDisk(_) => wide[4..].to_vec(),
            Prefix::VerbatimUNC(..) => [92, 92]
                .into_iter()
                .chain(wide[8..].iter().copied())
                .collect(),
            _ => return None,
        },
        _ => return None,
    };
    Some(PathBuf::from(std::ffi::OsString::from_wide(&plain)))
}

#[cfg(not(windows))]
fn strip_verbatim(_path: &Path) -> Option<PathBuf> {
    None
}

/// `path` without the verbatim prefix that canonicalizing gives it on Windows, as Python's resolve
/// writes it, so that a folder as a user writes it is a prefix of the paths in it. A path that only
/// the prefix can name keeps it: one with a name that ends in a dot or a space, or that is a
/// device's, such as NUL. A long one is fine: the standard library adds the prefix back when it
/// opens one.
fn plain(path: PathBuf) -> PathBuf {
    let Some(plain) = strip_verbatim(&path) else {
        return path;
    };
    const DEVICES: [&str; 4] = ["CON", "PRN", "AUX", "NUL"];
    let safe = path.components().all(|part| match part {
        Component::Normal(name) => {
            let name = name.to_string_lossy();
            let stem = name
                .split('.')
                .next()
                .unwrap_or("")
                .trim_end()
                .to_ascii_uppercase();
            let numbered = (stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.len() == 4
                && stem.as_bytes()[3].is_ascii_digit();
            !name.ends_with(['.', ' '])
                && !name.contains('/')
                && !DEVICES.contains(&stem.as_str())
                && !numbered
        }
        _ => true,
    });
    if safe { plain } else { path }
}

/// The absolute `path` resolved one component at a time, as os.path.realpath does: `..` leaves the
/// folder resolved so far, each step that exists is resolved, links and all, and a link whose target
/// is missing is still followed to that target. `depth` counts the links followed, to stop a loop.
fn realpath(path: &Path, depth: u32) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => {
                out.push(other.as_os_str());
                if let Ok(real) = fs::canonicalize(&out) {
                    out = real;
                } else if depth < 40
                    && let Ok(target) = fs::read_link(&out)
                {
                    out.pop();
                    out = realpath(&out.join(target), depth + 1);
                }
            }
        }
    }
    out
}

/// `path` in the form two paths compare in: without a verbatim prefix, which one may keep and the
/// other not.
fn comparable(path: &Path) -> PathBuf {
    strip_verbatim(path).unwrap_or_else(|| path.to_path_buf())
}

/// Refuse an output folder inside the SIICL repository (see CLAUDE.md): the checkout siicl runs
/// from (`root`, or [`project_root`] when `None`), or any other, such as the main checkout around a
/// worktree. Returns the folder resolved.
pub fn ensure_outside_repo(path: &Path, root: Option<&Path>) -> Result<PathBuf, OutputPathError> {
    let resolved = resolve(path);
    let mut root = root.map(Path::to_path_buf).or_else(project_root);
    if !root
        .as_deref()
        .is_some_and(|root| comparable(&resolved).starts_with(comparable(&resolve(root))))
    {
        root = checkout_around(&resolved);
    }
    match root {
        Some(root) => Err(OutputPathError {
            path: resolved,
            root,
        }),
        None => Ok(resolved),
    }
}

/// Whether `path` is a symbolic link, or a junction on Windows (which the standard library counts as
/// a link there), which siicl does not write through.
pub fn is_link(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
}

/// Write `data` as the file `path` without following a link there. The bytes go to a new file in the
/// same folder, which then takes `path`'s name: a rename replaces a link (or a file) at `path` rather
/// than what it leads to, and a reader never sees part of the file.
pub fn write_file(path: &Path, data: &[u8]) -> io::Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no file name"))?;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (temp, mut file) = loop {
        let mut temp_name = OsString::from(".");
        temp_name.push(name);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        temp_name.push(format!(".{}-{n}.tmp", std::process::id()));
        let temp = folder.join(temp_name);
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        // Only its owner may read it, as Python's tempfile.mkstemp has it.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };
    let result = file.write_all(data).and_then(|()| {
        drop(file);
        fs::rename(&temp, path)
    });
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
