#!/usr/bin/env bash
# Compare the Rust siicl with the Python reference, the code tagged pyref-1, on the same arguments.
#
#   scripts/parity.sh [--ignore REGEX]... COMMAND ARGS...
#
# for example: scripts/parity.sh boot /mnt/d/switch_2/<file>.nup --gpu null --seconds 60
#
# Each side runs with a cache folder of its own ($XDG_CACHE_HOME), so a command writes its default
# output folder there, and the script compares, for the two sides:
#   - the exit status,
#   - standard output (standard error, which reports wall-clock times, is kept but not compared),
#   - every file the command wrote to its siicl folder there, byte for byte.
# It prints the first line that differs and exits 1, or prints "same" and exits 0. --ignore drops
# the lines that match REGEX (grep -E) from standard output and from .log files before comparing,
# such as the Vulkan device and window lines of a boot.
#
# The reference runs from a worktree of the tag at ~/.cache/siicl-reference ($SIICL_REFERENCE_DIR),
# made and built the first time (dynarmic included, with CMake), and on dynarmic: a boot gets
# --cpu dynarmic, which fails instead of falling back to Unicorn. Its output is cached under
# ~/.cache/siicl/parity/reference by the tag's commit, the arguments, and the size and time of each
# argument that is a file, so a reference run is made once.
#
# The candidate is target/release/siicl of this checkout, or the command $SIICL_CANDIDATE gives
# (split on spaces). SIICL_REFERENCE names another revision than pyref-1, and SIICL_REFERENCE_COMMAND
# a command to run instead of the reference worktree's siicl (for the script's own tests).
#
# Both sides see the same arguments from the same folder. An argument that is a file or folder is
# part of the cache key with the size and time of each file in it. --out and --save are refused:
# both sides would write to the same place. Where a side's standard output or a log names its cache
# folder, the folder is written as <cache>, so the two sides compare equal.
#
# All output stays in ~/.cache/siicl: never put what this script writes in the repository.
set -euo pipefail

repo=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
rev=${SIICL_REFERENCE:-pyref-1}
ref=${SIICL_REFERENCE_DIR:-$HOME/.cache/siicl-reference}
work=${XDG_CACHE_HOME:-$HOME/.cache}/siicl/parity

ignore=()
while [[ ${1:-} == --ignore ]]; do
    if [[ $# -lt 2 ]]; then
        echo "parity: --ignore needs a pattern" >&2
        exit 2
    fi
    ignore+=(-e "$2")
    shift 2
done
if [[ $# -eq 0 ]]; then
    sed -n '4,6p' "$0" | sed 's/^# *//'
    exit 2
fi

case $work/ in
"$repo"/*)
    echo "parity: $work is in the repository; the output of a dump stays outside it" >&2
    exit 2
    ;;
esac

commit=$(git -C "$repo" rev-parse --verify --quiet "$rev^{commit}") || {
    echo "parity: no revision $rev; fetch the tags with: git fetch origin --tags" >&2
    exit 2
}

for arg in "$@"; do
    case $arg in
    # and the abbreviations argparse accepts
    --o | --o=* | --ou* | --sa* | --sav* | --save*)
        echo "parity: $arg would have both sides write to the same place; let each use its cache folder" >&2
        exit 2
        ;;
    --c | --c=* | --cp*)
        echo "parity: $arg: the reference runs on dynarmic, as the Rust siicl does" >&2
        exit 2
        ;;
    esac
done

if [[ -n ${SIICL_REFERENCE_COMMAND:-} ]]; then
    read -ra reference_command <<<"$SIICL_REFERENCE_COMMAND"
else
    reference_command=(uv run --offline --frozen --project "$ref" siicl)
fi

# One run at a time uses the reference worktree, which holds one revision.
mkdir -p "$work" "$(dirname "$ref")"
exec 9>"$ref.lock"
flock 9

# The reference worktree, at the tag's commit, with its virtual environment and dynarmic built.
if [[ -n ${SIICL_REFERENCE_COMMAND:-} ]]; then
    :
elif [[ ! -e $ref/.git ]]; then
    git -C "$repo" worktree add --detach "$ref" "$commit" >&2
fi
if [[ -z ${SIICL_REFERENCE_COMMAND:-} ]]; then
    if [[ -n $(git -C "$ref" status --porcelain --untracked-files=no) ]]; then
        echo "parity: $ref has changes; the reference must be the tag as it is" >&2
        exit 2
    fi
    if [[ $(git -C "$ref" rev-parse HEAD) != "$commit" ]]; then
        git -C "$ref" checkout --quiet --detach "$commit"
        rm -rf "$ref/build/native"
    fi
    git -C "$ref" submodule update --init --quiet native/dynarmic
    if [[ ! -e $ref/build/native/libsiicl_dynarmic.so ]]; then
        cmake -S "$ref/native" -B "$ref/build/native" -G Ninja -DCMAKE_BUILD_TYPE=Release >&2
        cmake --build "$ref/build/native" >&2
    fi
    # Set up the environment here, online, so that a missing package fails now and is never
    # cached as the reference's output.
    uv sync --quiet --frozen --project "$ref"
fi

if [[ -n ${SIICL_CANDIDATE:-} ]]; then
    read -ra candidate <<<"$SIICL_CANDIDATE"
else
    candidate=("$repo/target/release/siicl")
    if [[ ! -x ${candidate[0]} ]]; then
        echo "parity: no ${candidate[0]}: build the siicl program with cargo build --release, or name a candidate in SIICL_CANDIDATE" >&2
        exit 2
    fi
fi

# uv keeps its own cache where it always does, not in the side's cache folder.
uv_cache=$(uv cache dir)

# The key of the reference run: the commit, the arguments, and each file argument's size and time.
key=$( {
    printf '%s\0' "$commit" "${reference_command[@]}" -- "$@"
    for arg in "$@"; do
        arg=${arg#--*=}  # the value of --option=value
        if [[ -e $arg ]]; then
            realpath -e -- "$arg"
        fi
        if [[ -f $arg ]]; then
            stat -L -c '%s %.9Y' -- "$arg"
        elif [[ -d $arg ]]; then
            (cd -- "$arg" && find -L . -type f -printf '%p %s %T@\n' | LC_ALL=C sort)
        fi
    done
} | sha256sum | cut -c1-16)

# run SIDE COMMAND...: run COMMAND with SIDE's cache folder, keeping its output and exit status.
run() {
    local side=$1
    shift
    mkdir -p "$side/cache/siicl"
    local status=0
    XDG_CACHE_HOME=$side/cache UV_CACHE_DIR=$uv_cache "$@" >"$side/stdout" 2>"$side/stderr" || status=$?
    echo "$status" >"$side/status"
}

mkdir -p "$work/reference" "$work/candidate"
reference=$work/reference/$key
if [[ ! -e $reference/status ]]; then
    args=("$@")
    if [[ $1 == boot ]]; then
        args=(boot --cpu dynarmic "${@:2}")  # before any --
    fi
    echo "parity: running the reference ($rev)" >&2
    part=$(mktemp -d "$reference.XXXXXX")
    run "$part" "${reference_command[@]}" "${args[@]}"
    if [[ $(cat "$part/status") -ge 126 && ! -s $part/stdout ]]; then
        echo "parity: the reference did not start:" >&2
        cat "$part/stderr" >&2
        rm -rf "$part"
        exit 2
    fi
    # Another run of the same command may have finished first: keep its output.
    mv -T "$part" "$reference" 2>/dev/null || rm -rf "$part"
fi
# A folder of this run's own, kept when the two sides differ.
candidate_out=$(mktemp -d "$work/candidate/$key.XXXXXX")
echo "parity: running ${candidate[*]}" >&2
run "$candidate_out" "${candidate[@]}" "$@"
exec 9>&-
if [[ $(cat "$candidate_out/status") -ge 126 && ! -s $candidate_out/stdout ]]; then
    echo "parity: the candidate did not start:" >&2
    cat "$candidate_out/stderr" >&2
    exit 2
fi

# filtered SIDE FILE: standard output or a log without the ignored lines, and with a side's cache
# folder (the reference's is named as it ran, before it took its final name) written as <cache>; any
# other file as it is.
filtered() {
    local path=$1/$2 status=0
    if [[ $2 == stdout || $2 == *.log ]]; then
        if [[ ${#ignore[@]} -gt 0 ]]; then
            grep -Ev "${ignore[@]}" -- "$path" || status=$?
            if [[ $status -gt 1 ]]; then
                echo "parity: grep failed on an --ignore pattern" >&2
                exit 2
            fi
        else
            cat -- "$path"
        fi | sed -E "s|$(sed 's/[][\\.*^$|(){}?+]/\\&/g' <<<"$work")/[a-z]+/[^/]*/cache|<cache>|g"
    else
        cat -- "$path"
    fi
}

# Say where two files first differ, and fail.
differ() {
    local name=$1 a=$2 b=$3 line
    line=$(cmp -- "$a" "$b" 2>&1 | sed -n 's/.*line \([0-9]*\).*/\1/p') || true
    echo "differ: $name (the candidate's output is in $candidate_out)"
    if [[ -n $line ]]; then
        echo "  line $line, reference: $(sed -n "${line}p" -- "$a")"
        echo "  line $line, candidate: $(sed -n "${line}p" -- "$b")"
    else
        cmp -- "$a" "$b" || true
    fi
    exit 1
}

if [[ $(cat "$reference/status") != "$(cat "$candidate_out/status")" ]]; then
    echo "differ: exit status, reference $(cat "$reference/status"), candidate $(cat "$candidate_out/status")"
    exit 1
fi
files() {
    (cd "$1/cache/siicl" && find . -type f -printf '%P\0' | LC_ALL=C sort -z)
}
if ! cmp -s <(files "$reference") <(files "$candidate_out"); then
    echo "differ: the files written"
    diff <(files "$reference" | tr '\0' '\n') <(files "$candidate_out" | tr '\0' '\n') | sed -n '2,11p'
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
check() {
    filtered "$reference" "$1" >"$tmp/a"
    filtered "$candidate_out" "$1" >"$tmp/b"
    cmp -s "$tmp/a" "$tmp/b" || differ "$1" "$tmp/a" "$tmp/b"
}
check stdout
while IFS= read -r -d '' f; do
    check "cache/siicl/$f"
done < <(files "$reference")
rm -rf "$candidate_out"
echo same
