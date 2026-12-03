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
# An argument that is an existing WSL path is passed to Windows as its Windows path. Keep dumps
# and save data on a Windows drive, where Windows reads them at full speed.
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
    local tracked stale dll
    mkdir -p "$dest/build/native"
    tracked=$(git -C "$repo" ls-files --cached --others --exclude-standard)
    rsync -rlt --files-from=<(echo "$tracked") "$repo/" "$dest/"
    # Remove the files that are no longer tracked from the folders the copy runs and tests.
    stale=$(comm -13 <(echo "$tracked" | sort) <(cd "$dest" && find src tests docs -type f -not -path '*/__pycache__/*' | sort))
    if [[ -n $stale ]]; then
        (cd "$dest" && echo "$stale" | xargs -d '\n' rm -f)
    fi
    for dll in "$repo"/build/native-windows/*.dll; do
        if [[ -e $dll ]]; then
            cp -u "$dll" "$dest/build/native/"
        fi
    done
}

windows_args() {
    local arg
    for arg in "$@"; do
        if [[ $arg == /* && -e $arg ]]; then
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
