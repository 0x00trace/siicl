#!/usr/bin/env bash
# Run siicl natively on Windows from WSL.
#
#   scripts/windows.sh sync          copy the checkout and the Windows DLLs to the Windows side
#   scripts/windows.sh run ARGS...   sync, then run `siicl ARGS...` there with uv for Windows
#   scripts/windows.sh test ARGS...  sync, then run `pytest ARGS...` there
#
# The repository stays on WSL's disk: Windows reads WSL's files several times slower than WSL
# copies them. So the script copies the files git tracks or doesn't ignore, and the DLLs that the MinGW build
# writes to build/native-windows (see native/CMakeLists.txt), to a run folder on the Windows side:
# %USERPROFILE%\siicl, or the WSL path $SIICL_WINDOWS_DIR names. That folder is not a repository.
#
# The script keeps the list of files it copied in the run folder's .siicl-run-folder, and of the
# DLLs in .siicl-run-folder-dlls, and removes only files on those lists that the checkout no longer
# has. It refuses a folder without the list that holds other files.
#
# An argument that is a path on a Windows drive (/mnt/d/...), or an existing WSL path, is passed to
# Windows as its Windows path. Keep dumps and save data on a Windows drive, where Windows reads them
# at full speed.
#
# Needs uv for Windows (winget.exe install astral-sh.uv), which fetches Python and Unicorn.
set -euo pipefail

repo=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)

windows_env() {
    cmd.exe /d /c "echo %$1%" 2>/dev/null | tr -d '\r'
}

dest=${SIICL_WINDOWS_DIR:-$(wslpath "$(windows_env USERPROFILE)")/siicl}

uv_exe() {
    if command -v uv.exe >/dev/null; then
        command -v uv.exe
        return
    fi
    local links
    links="$(wslpath "$(windows_env LOCALAPPDATA)")/Microsoft/WinGet/Links/uv.exe"
    if [[ -e $links ]]; then
        echo "$links"
        return
    fi
    echo "uv for Windows not found; install it with: winget.exe install astral-sh.uv" >&2
    exit 1
}

sync() {
    local marker=$dest/.siicl-run-folder dll_marker=$dest/.siicl-run-folder-dlls all list f dll name
    local -A keep=() keep_folded=() built=()
    if [[ -d $dest && ! -e $marker && -n $(ls -A "$dest") ]]; then
        echo "$dest holds files this script did not copy. Choose a new folder with SIICL_WINDOWS_DIR, or," >&2
        echo "if an earlier version of this script made it, adopt it with: touch '$marker'" >&2
        exit 1
    fi
    all=$(mktemp)
    list=$(mktemp)
    if ! git -C "$repo" ls-files -z --cached --others --exclude-standard >"$all"; then
        echo "git could not list the checkout's files; nothing was copied" >&2
        exit 1
    fi
    mkdir -p "$dest/build/native"
    # The files git tracks or doesn't ignore, but not a deleted file whose deletion isn't staged yet.
    while IFS= read -r -d '' f; do
        if [[ -e $repo/$f || -L $repo/$f ]]; then
            printf '%s\0' "$f"
            keep[$f]=1
            keep_folded[${f,,}]=1
        fi
    done <"$all" >"$list"
    rsync -rlt --from0 --files-from="$list" "$repo/" "$dest/"
    # Remove the files an earlier sync copied that the checkout no longer has: not one that Windows,
    # which ignores case, sees as a file still copied, and never through a link out of the folder.
    if [[ -s $marker ]]; then
        while IFS= read -r -d '' f; do
            if [[ -z ${keep[$f]+x} && -z ${keep_folded[${f,,}]+x} ]] && in_run_folder "$f" \
                && [[ -f $dest/$f || -L $dest/$f ]]; then
                rm -f -- "$dest/$f"
            fi
        done <"$marker"
    fi
    cp "$list" "$marker"
    # The DLLs of this checkout's build, in place of those an earlier sync copied from another one.
    for dll in "$repo"/build/native-windows/*.dll; do
        if [[ -e $dll ]]; then
            name=$(basename "$dll")
            built[$name]=1
            # An unchanged DLL stays: Windows can't replace one that a running boot has loaded.
            cmp -s "$dll" "$dest/build/native/$name" || cp -f "$dll" "$dest/build/native/"
        fi
    done
    if [[ -e $dll_marker ]]; then
        while IFS= read -r name; do
            if [[ -n $name && -z ${built[$name]+x} && -f $dest/build/native/$name ]]; then
                rm -f -- "$dest/build/native/$name"
                echo "removed $name from the run folder: build/native-windows has none (see CLAUDE.md)" >&2
            fi
        done <"$dll_marker"
    fi
    printf '%s\n' "${!built[@]}" >"$dll_marker"
    rm -f "$all" "$list"
}

# Whether no folder on the way to a path in the run folder is a link (or a Windows junction).
in_run_folder() {
    local d
    d=$(dirname "$1")
    while [[ $d != . && $d != / ]]; do
        [[ -L $dest/$d ]] && return 1
        d=$(dirname "$d")
    done
    return 0
}

windows_args() {
    local arg rest
    for arg in "$@"; do
        if [[ $arg == /* && -e $arg ]]; then
            wslpath -w "$arg"
        elif [[ $arg =~ ^/mnt/([a-zA-Z])(/.*)?$ ]]; then  # on a Windows drive, not made yet
            rest=${BASH_REMATCH[2]:-/}
            printf '%s:%s\n' "${BASH_REMATCH[1]^^}" "${rest//\//\\}"
        else
            printf '%s\n' "$arg"
        fi
    done
}

run_in_dest() {
    local uv args
    uv=$(uv_exe)
    mapfile -t args < <(windows_args "${@:2}")
    cd "$dest"
    # Python 3.14 on Windows writes text in the locale's encoding unless told otherwise.
    PYTHONUTF8=1 WSLENV="${WSLENV:+$WSLENV:}PYTHONUTF8" "$uv" run "$1" "${args[@]}"
}

case ${1:-} in
sync)
    sync
    echo "synced to $dest"
    ;;
run)
    sync
    run_in_dest siicl "${@:2}"
    ;;
test)
    sync
    run_in_dest pytest "${@:2}"
    ;;
*)
    sed -n '4,6p' "$0" | sed 's/^# *//'
    exit 2
    ;;
esac
