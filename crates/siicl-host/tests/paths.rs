//! Where siicl writes its output, on Linux and on Windows, and the guard that keeps it out of the
//! repository. Ported from tests/test_paths.py and tests/test_cli.py.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use siicl_host::paths::{self, cache_dir_for};
use siicl_host::testkit::TempDir;

fn env_of(vars: &[(&str, &Path)]) -> impl Fn(&str) -> Option<OsString> + use<> {
    let vars: Vec<(String, OsString)> = vars
        .iter()
        .map(|(k, v)| (k.to_string(), v.as_os_str().into()))
        .collect();
    move |name| vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
}

#[test]
fn test_the_cache_folder_is_under_xdg_cache_home_on_linux() {
    let tmp = TempDir::new();
    let home = PathBuf::from("/home/someone");
    assert_eq!(
        cache_dir_for(
            false,
            env_of(&[("XDG_CACHE_HOME", tmp.path())]),
            home.clone()
        ),
        tmp.path().join("siicl")
    );
    assert_eq!(
        cache_dir_for(false, env_of(&[]), home.clone()),
        home.join(".cache").join("siicl")
    );
    // An empty variable counts as unset, as Python's `os.environ.get(...) or ...` has it.
    assert_eq!(
        cache_dir_for(
            false,
            env_of(&[("XDG_CACHE_HOME", Path::new(""))]),
            home.clone()
        ),
        home.join(".cache").join("siicl")
    );
}

#[test]
fn test_the_cache_folder_is_under_local_app_data_on_windows() {
    let tmp = TempDir::new();
    let xdg = tmp.path().join("xdg"); // not read on Windows
    let env = env_of(&[("LOCALAPPDATA", tmp.path()), ("XDG_CACHE_HOME", &xdg)]);
    assert_eq!(
        cache_dir_for(true, env, PathBuf::from("C:/Users/someone")),
        tmp.path().join("siicl")
    );
    let home = PathBuf::from("C:/Users/someone");
    assert_eq!(
        cache_dir_for(true, env_of(&[]), home.clone()),
        home.join("AppData").join("Local").join("siicl")
    );
}

fn checkout(folder: &Path, name: &str) {
    fs::create_dir_all(folder).unwrap();
    fs::write(
        folder.join("pyproject.toml"),
        format!("[project]\nname = \"{name}\"\n"),
    )
    .unwrap();
}

#[test]
fn test_output_inside_another_checkout_is_refused() {
    // A worktree's guard knows its own tree; the main checkout around it, or another clone, is a
    // SIICL checkout too.
    let tmp = TempDir::new();
    let other = tmp.path().join("siicl");
    checkout(&other, "siicl");
    let err = paths::ensure_outside_repo(
        &other.join("docs").join("out"),
        Some(&tmp.path().join("this")),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("inside the SIICL repository"),
        "{err}"
    );
}

#[test]
fn test_output_inside_another_project_is_allowed() {
    let tmp = TempDir::new();
    let project = tmp.path().join("other");
    checkout(&project, "other");
    let out = project.join("out");
    let resolved = paths::ensure_outside_repo(&out, Some(&tmp.path().join("this"))).unwrap();
    assert_eq!(resolved, paths::resolve(&project).join("out"));
}

#[cfg(unix)]
#[test]
fn test_output_inside_a_checkout_whose_marker_is_unreadable_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    // A pyproject.toml that can't be read can't show the folder isn't a checkout.
    let tmp = TempDir::new();
    let other = tmp.path().join("siicl");
    checkout(&other, "siicl");
    let marker = other.join("pyproject.toml");
    fs::set_permissions(&marker, fs::Permissions::from_mode(0o000)).unwrap();
    let readable = fs::read(&marker).is_ok(); // root reads it anyway
    let result = paths::ensure_outside_repo(&other.join("out"), Some(&tmp.path().join("this")));
    fs::set_permissions(&marker, fs::Permissions::from_mode(0o644)).unwrap();
    if readable {
        eprintln!("skipped: needs a file its owner can't read");
        return;
    }
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("inside the SIICL repository")
    );
}

#[test]
fn test_refuses_output_inside_the_repo() {
    let tmp = TempDir::new();
    let root = paths::resolve(tmp.path()).join("repo");
    fs::create_dir_all(root.join("sub")).unwrap();
    assert!(paths::ensure_outside_repo(&root.join("sub"), Some(&root)).is_err());
    let elsewhere = tmp.path().join("elsewhere");
    assert_eq!(
        paths::ensure_outside_repo(&elsewhere, Some(&root)).unwrap(),
        paths::resolve(tmp.path()).join("elsewhere")
    );
}

#[test]
fn test_finds_this_repository_as_project_root() {
    // The test executable runs from target/ in the checkout. CI runs the Windows tests from a folder
    // of their own, with no checkout around them.
    // Cargo's --target-dir can put it elsewhere.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let exe = fs::canonicalize(std::env::current_exe().unwrap()).unwrap();
    let workspace = manifest.parent().and_then(Path::parent);
    if !workspace.is_some_and(|w| fs::canonicalize(w).is_ok_and(|w| exe.starts_with(w))) {
        eprintln!("skipped: not run from a checkout");
        return;
    }
    let root = paths::project_root().expect("the test runs inside a checkout");
    assert!(
        root.join("crates").join("siicl-host").is_dir(),
        "{}",
        root.display()
    );
}

#[test]
fn resolve_folds_dots_in_the_part_that_does_not_exist() {
    let tmp = TempDir::new();
    let real = paths::resolve(tmp.path());
    let path = tmp
        .path()
        .join("a")
        .join("..")
        .join("b")
        .join(".")
        .join("c");
    assert_eq!(paths::resolve(&path), real.join("b").join("c"));
}

#[cfg(unix)]
#[test]
fn resolve_follows_a_link_after_a_folded_missing_folder() {
    // As Python's Path.resolve: "missing/.." folds away, and the link after it is still followed.
    let tmp = TempDir::new();
    let real = paths::resolve(tmp.path());
    let other = real.join("siicl");
    checkout(&other, "siicl");
    std::os::unix::fs::symlink(&other, real.join("link")).unwrap();
    let path = real.join("missing").join("..").join("link").join("out");
    assert_eq!(paths::resolve(&path), other.join("out"));
    assert!(paths::ensure_outside_repo(&path, Some(&real.join("this"))).is_err());
}

#[cfg(unix)]
#[test]
fn resolve_follows_a_link_whose_target_is_missing() {
    // As Python's Path.resolve: the `..` after a dangling link leaves the link's target, not the link.
    let tmp = TempDir::new();
    let real = paths::resolve(tmp.path());
    let other = real.join("siicl");
    checkout(&other, "siicl");
    fs::create_dir(real.join("out")).unwrap();
    std::os::unix::fs::symlink(other.join("missing"), real.join("out").join("link")).unwrap();
    let path = real.join("out").join("link").join("..").join("frames");
    assert_eq!(paths::resolve(&path), other.join("frames"));
    assert!(paths::ensure_outside_repo(&path, Some(&real.join("this"))).is_err());
}

#[test]
fn a_root_given_as_written_still_holds_its_folders() {
    // On Windows the resolved folder must not be a verbatim (\\?\) path that a root as the user
    // writes it, such as C:\Users\..., is not a prefix of.
    let tmp = TempDir::new();
    let root = tmp.path().join("repo");
    fs::create_dir_all(root.join("sub")).unwrap();
    assert!(paths::ensure_outside_repo(&root.join("sub"), Some(&root)).is_err());
    let resolved = paths::resolve(&root);
    assert!(
        !resolved.to_string_lossy().starts_with(r"\\?\"),
        "{}",
        resolved.display()
    );
}

#[test]
fn a_root_holds_its_folders_whatever_their_length() {
    // Past 260 characters a Windows path keeps the verbatim prefix it is resolved with, unless the
    // root's resolved path drops it the same way.
    let tmp = TempDir::new();
    let root = tmp.path().join("repo");
    let deep = root
        .join("a".repeat(100))
        .join("b".repeat(100))
        .join("c".repeat(80))
        .join("sub");
    fs::create_dir_all(&deep).unwrap();
    assert!(paths::ensure_outside_repo(&deep, Some(&root)).is_err());
}

#[cfg(windows)]
#[test]
fn a_verbatim_path_keeps_a_name_only_it_can_hold() {
    // \\?\...\frames. names a folder "frames." that a plain path can't: Windows drops the dot.
    let tmp = TempDir::new();
    fs::create_dir(tmp.path().join("frames")).unwrap();
    let base = paths::resolve(tmp.path());
    let verbatim = PathBuf::from(format!(r"\\?\{}\frames.", base.display()));
    let resolved = paths::resolve(&verbatim);
    assert_ne!(resolved, base.join("frames"));
    assert!(
        resolved.to_string_lossy().ends_with("frames."),
        "{}",
        resolved.display()
    );
}

#[cfg(windows)]
#[test]
fn a_root_holds_a_verbatim_folder_in_it() {
    let tmp = TempDir::new();
    let root = tmp.path().join("repo");
    fs::create_dir_all(&root).unwrap();
    let verbatim = PathBuf::from(format!(r"\\?\{}\frames.", paths::resolve(&root).display()));
    assert!(paths::ensure_outside_repo(&verbatim, Some(&root)).is_err());
}

#[cfg(windows)]
#[test]
fn a_plain_path_keeps_a_name_that_is_not_unicode() {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    let tmp = TempDir::new();
    let base = paths::resolve(tmp.path());
    let mut wide: Vec<u16> = std::ffi::OsString::from(format!(r"\\?\{}\", base.display()))
        .encode_wide()
        .collect();
    wide.extend([0x61, 0xD800, 0x62]); // a lone surrogate between two letters
    let odd = PathBuf::from(std::ffi::OsString::from_wide(&wide));
    let resolved = paths::resolve(&odd);
    let name: Vec<u16> = resolved.file_name().unwrap().encode_wide().collect();
    assert_eq!(name, [0x61, 0xD800, 0x62]);
}

#[test]
fn an_empty_path_is_the_current_folder() {
    // As Python's Path(""), which is ".".
    let cwd = paths::resolve(&std::env::current_dir().unwrap());
    assert_eq!(paths::resolve(Path::new("")), cwd);
    assert_eq!(
        paths::resolve(Path::new("")),
        paths::resolve(Path::new("."))
    );
}

#[cfg(unix)]
#[test]
fn write_file_makes_a_file_only_its_owner_reads() {
    // As Python's tempfile.mkstemp, whose file takes the name.
    use std::os::unix::fs::PermissionsExt;
    let tmp = TempDir::new();
    let path = tmp.path().join("out.bin");
    paths::write_file(&path, b"one").unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[test]
fn write_file_leaves_no_temporary_file() {
    let tmp = TempDir::new();
    let path = tmp.path().join("out.bin");
    paths::write_file(&path, b"one").unwrap();
    paths::write_file(&path, b"two").unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"two");
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);
}
