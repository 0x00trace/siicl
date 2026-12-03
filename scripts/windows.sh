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
# The script keeps the list of files it copied in the run folder's .siicl-run-folder, and removes
# only files on that list that the checkout no longer has. It refuses a folder that holds other files.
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
    local marker=$dest/.siicl-run-folder list f dll name
    local -A keep=()
    if [[ -d $dest && ! -e $marker && -n $(ls -A "$dest") ]] && ! earlier_copy; then
        echo "$dest holds files this script did not copy; set SIICL_WINDOWS_DIR to a new folder" >&2
        exit 1
    fi
    mkdir -p "$dest/build/native"
    # The files git tracks or doesn't ignore, but not a deleted file whose deletion isn't staged yet.
    list=$(mktemp)
    while IFS= read -r -d '' f; do
        if [[ -e $repo/$f || -L $repo/$f ]]; then
            printf '%s\0' "$f"
            keep[$f]=1
        fi
    done < <(git -C "$repo" ls-files -z --cached --others --exclude-standard) >"$list"
    rsync -rlt --from0 --files-from="$list" "$repo/" "$dest/"
    # Remove the files an earlier sync copied that the checkout no longer has.
    if [[ -e $marker ]]; then
        while IFS= read -r -d '' f; do
            if [[ -z ${keep[$f]+x} && ( -f $dest/$f || -L $dest/$f ) ]]; then
                rm -f -- "$dest/$f"
            fi
        done <"$marker"
    else  # a folder copied before the list was kept: the old rule, within the folders it ran and tested
        (cd "$dest" && find src tests docs -type f -not -path '*/__pycache__/*' -print0) | while IFS= read -r -d '' f; do
            if [[ -z ${keep[$f]+x} ]]; then
                rm -f -- "$dest/$f"
            fi
        done
    fi
    mv "$list" "$marker"
    # The DLLs of this checkout's build, replacing any another checkout left there.
    for dll in "$dest"/build/native/*.dll; do
        name=$(basename "$dll")
        if [[ -e $dll && ! -e $repo/build/native-windows/$name ]]; then
            rm -f -- "$dll"
            echo "removed $name from the run folder: build/native-windows has none (see CLAUDE.md to build it)" >&2
        fi
    done
    for dll in "$repo"/build/native-windows/*.dll; do
        if [[ -e $dll ]]; then
            cp -f "$dll" "$dest/build/native/"
        fi
    done
}

# Whether the run folder is a copy this script made before it kept its list: a siicl checkout
# without git.
earlier_copy() {
    [[ ! -e $dest/.git ]] && grep -qs '^name = "siicl"' "$dest/pyproject.toml"
}

windows_args() {
    local arg
    for arg in "$@"; do
        if [[ $arg =~ ^/mnt/([a-zA-Z])(/.*)?$ ]]; then  # on a Windows drive, whether it exists yet or not
            local rest=${BASH_REMATCH[2]:-/}
            printf '%s:%s\n' "${BASH_REMATCH[1]^^}" "${rest//\//\\}"
        elif [[ $arg == /* && -e $arg ]]; then
            wslpath -w "$arg"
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
