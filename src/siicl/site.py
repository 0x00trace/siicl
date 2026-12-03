"""The progress site: one static page about the roadmap and how far the work has come.

`siicl site` builds it from the repository alone: the current docs/roadmap.md, and for each first-parent commit
of HEAD its date, subject, pull request, roadmap and number of tests. The page inlines that data as JSON, so it
also works opened from a file, and it makes no request to any other host. GitHub Actions builds it on each push
to main and deploys it to GitHub Pages (.github/workflows/pages.yml).

The page itself (index.html, style.css, app.js, the font and the icon) is in site_assets/, next to this file.
"""

from __future__ import annotations

import difflib
import html
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from siicl import roadmap

ASSETS = Path(__file__).with_name("site_assets")
ROADMAP = "docs/roadmap.md"
DATA_MARK = "{{data}}"

# A test is a function named test_ in a Python file under tests/, as pytest collects them.
TEST_PATTERN = r"^[[:space:]]*(async[[:space:]]+)?def test_"
TEST_PATHS = "tests/*.py"

# The type of a conventional commit, as the word the timeline shows.
KINDS = {
    "feat": "Feature",
    "fix": "Fix",
    "docs": "Docs",
    "chore": "Chore",
    "refactor": "Refactor",
    "test": "Test",
    "perf": "Performance",
    "build": "Build",
    "ci": "Build",
    "style": "Chore",
    "revert": "Revert",
}
OTHER_KIND = "Change"

SQUASH = re.compile(r"^(?P<title>.*?)\s*\(#(?P<pr>\d+)\)$")
MERGE = re.compile(r"^Merge pull request #(?P<pr>\d+) from (?P<branch>\S+)")
CONVENTIONAL = re.compile(r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^)]*)\))?!?:\s*(?P<text>\S.*)$")
WEB_SCHEMES = ("http", "https")
REMOTE_SCHEMES = (*WEB_SCHEMES, "ssh", "git")
HOST = re.compile(r"[A-Za-z0-9.-]+")


class SiteError(RuntimeError):
    pass


@dataclass(frozen=True)
class Commit:
    sha: str
    date: str
    """The committer date, in ISO 8601 with the committer's time zone."""
    subject: str
    body: str


def _git(root: Path, *args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    """Run git in root. Its output is parsed, so settings that change the output for a reader (colors and
    signatures) are turned off whatever the user's configuration says."""
    try:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "color.ui=never", "-c", "log.showSignature=false", *args],
            input=stdin,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as err:
        raise SiteError("git is not installed") from err


def _text(out: bytes) -> str:
    return out.decode("utf-8", errors="replace")


def first_parent_log(root: Path, rev: str = "HEAD") -> list[Commit]:
    """The first-parent commits of rev, oldest first: on main, one for each merged pull request.

    A shallow clone holds only part of the history, so it is refused rather than shown as the whole.
    """
    shallow = _git(root, "rev-parse", "--is-shallow-repository")
    if shallow.returncode == 0 and _text(shallow.stdout).strip() == "true":
        raise SiteError(
            f"{root} is a shallow clone, so it has only part of the history. Fetch the whole history with "
            "`git fetch --unshallow` (in GitHub Actions, check out with fetch-depth: 0)"
        )
    r = _git(root, "log", "--first-parent", "--reverse", "--format=%H%x1f%cI%x1f%s%x1f%b%x1e", rev, "--")
    if r.returncode:
        raise SiteError(f"git log failed in {root}: {_text(r.stderr).strip()}")
    commits = []
    for record in _text(r.stdout).split("\x1e"):
        record = record.lstrip("\n")
        if record:
            sha, date, subject, body = record.split("\x1f", 3)
            commits.append(Commit(sha, date, subject, body.strip()))
    return commits


def pull_request(subject: str, body: str = "") -> tuple[int | None, str]:
    """The pull request number of a commit on main and its title.

    A squash merge ends its subject with (#N). A merge commit's subject is "Merge pull request #N from
    owner/branch", and the first line of its body is the title.
    """
    if m := MERGE.match(subject):
        title = next((line.strip() for line in body.splitlines() if line.strip()), m["branch"])
        return int(m["pr"]), title
    if m := SQUASH.match(subject):
        return int(m["pr"]), m["title"]
    return None, subject


def describe(title: str) -> tuple[str, str | None, str]:
    """The kind of change (Feature, Fix, ...), the scope, and the description in sentence case, from a
    conventional commit title such as "feat(boot): run games on dynarmic"."""
    m = CONVENTIONAL.match(title)
    if not m:
        return OTHER_KIND, None, _sentence_case(title.strip())
    return KINDS.get(m["type"].lower(), OTHER_KIND), m["scope"] or None, _sentence_case(m["text"].strip())


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def blobs(root: Path, specs: list[str]) -> list[str | None]:
    """The text of each object, such as "sha:docs/roadmap.md", or None where the commit has no such file."""
    if not specs:
        return []
    r = _git(root, "cat-file", "--batch", stdin="".join(f"{s}\n" for s in specs).encode())
    if r.returncode:
        raise SiteError(f"git cat-file failed: {_text(r.stderr).strip()}")
    out, pos, texts = r.stdout, 0, []
    for _ in specs:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        pos = end + 1
        if len(header) == 3 and header[1] in (b"blob", b"tree", b"commit", b"tag"):
            size = int(header[2])
            texts.append(_text(out[pos : pos + size]) if header[1] == b"blob" else None)
            pos += size + 1
        else:
            texts.append(None)
    return texts


def count_tests(root: Path, shas: list[str]) -> dict[str, int]:
    """The number of test functions in tests/ at each commit."""
    counts = dict.fromkeys(shas, 0)
    for i in range(0, len(shas), 200):
        chunk = shas[i : i + 200]
        r = _git(root, "grep", "--no-color", "--count", "--extended-regexp", TEST_PATTERN, *chunk, "--", TEST_PATHS)
        if r.returncode not in (0, 1):
            raise SiteError(f"git grep failed: {_text(r.stderr).strip()}")
        for line in _text(r.stdout).splitlines():
            where, _, n = line.rpartition(":")
            counts[where.partition(":")[0]] += int(n)
    return counts


def _repo_path(path: str) -> str | None:
    """The owner/repo part of a remote's path (a group may hold subgroups), without the slashes around it or
    .git, or None when the path doesn't name an owner and a repository."""
    path = path.strip("/").removesuffix(".git")
    parts = path.split("/")
    if len(parts) < 2 or any(p in ("", ".", "..") for p in parts) or ":" in path:
        return None
    return path


def web_url(remote: str) -> str | None:
    """The web address of a repository from the URL of a git remote, in its https, ssh or scp-like form, or
    None when the URL doesn't name a host, an owner and a repository.

    The address never keeps the user name or password of the URL, nor its query or fragment. An http(s) URL
    keeps its port, which the web server listens on too. The port of an ssh or git URL is the port of that
    transport, so the web address leaves it out.
    """
    remote = remote.strip()
    if not remote or any(c.isspace() for c in remote):
        return None
    if "://" in remote:
        try:
            parts = urlsplit(remote)
            port = parts.port
        except ValueError:
            return None
        scheme, host, path = parts.scheme.lower(), parts.hostname or "", _repo_path(parts.path)
        if scheme not in REMOTE_SCHEMES or path is None:
            return None
        if HOST.fullmatch(host) is None:
            if ":" not in host or re.fullmatch(r"[0-9a-f:.]+", host) is None:
                return None
            host = f"[{host}]"
        if scheme in WEB_SCHEMES:
            return f"{scheme}://{host}{f':{port}' if port else ''}/{path}"
        return f"https://{host}/{path}"
    # The scp-like form [user@]host:owner/repo: a colon before any slash, which a local path such as ../siicl
    # doesn't have.
    login, colon, rest = remote.partition(":")
    host = login.rpartition("@")[2]
    rest = re.split(r"[?#]", rest, maxsplit=1)[0]
    path = _repo_path(rest) if not rest.startswith("/") else None
    if not colon or "/" in login or HOST.fullmatch(host) is None or path is None:
        return None
    return f"https://{host}/{path}"


def repo_url(root: Path, given: str | None = None, env: Mapping[str, str] | None = None) -> str | None:
    """The repository's web address for links: the one given, else the one GitHub Actions names, else the
    address of the remote origin. None when there is none, or when origin is not a URL of that form (a local
    folder, say). An address given that doesn't name an owner and a repository is refused, and the page never
    shows the user name or password of a URL."""
    if given:
        url = web_url(given)
        if url is None:
            # The address may hold a password, so the message doesn't repeat it.
            raise SiteError(
                "the repository address given doesn't name a host, an owner and a repository, as in "
                "https://github.com/owner/repo"
            )
        return url
    env = os.environ if env is None else env
    if env.get("GITHUB_SERVER_URL") and env.get("GITHUB_REPOSITORY"):
        return f"{env['GITHUB_SERVER_URL'].rstrip('/')}/{env['GITHUB_REPOSITORY']}"
    r = _git(root, "remote", "get-url", "origin")
    return web_url(_text(r.stdout)) if r.returncode == 0 else None


def _parse(text: str | None) -> list[roadmap.Milestone] | None:
    if text is None:
        return None
    try:
        return roadmap.parse(text)
    except roadmap.RoadmapError:
        return None


def _progress_note(text: str | None, milestones: list[roadmap.Milestone] | None) -> tuple[int, str] | None:
    """The progress note of the current milestone, or None when it has none yet.

    Only when the stage tables can't be read, as in older documents, is there no current milestone; then it is
    the paragraph of the first milestone that has one.
    """
    notes = roadmap.details(text).progress if text is not None else {}
    if milestones is not None:
        number = roadmap.current(milestones).number
        return (number, notes[number]) if number in notes else None
    return min(notes.items()) if notes else None


StageKey = tuple[int, str, int]
"""A stage: its milestone, its name, and how many stages of that name come before it in the milestone."""
StageStates = dict[StageKey, tuple[int, str]]
"""Each stage of a roadmap by its key, as (number, status)."""


def stage_states(milestones: list[roadmap.Milestone]) -> StageStates:
    """Each stage of a roadmap by its key, as (number, status). The key doesn't hold the stage number, so a
    stage inserted before another doesn't make that one look new, and two stages of one name stay two."""
    states: StageStates = {}
    for m in milestones:
        seen: dict[str, int] = {}
        for s in m.stages:
            states[(m.number, s.name, seen.get(s.name, 0))] = (s.number, s.status)
            seen[s.name] = seen.get(s.name, 0) + 1
    return states


def _stage_events(sha: str, before: StageStates, after: StageStates) -> list[dict]:
    """How the stages changed from one readable roadmap to the next (see stage_states): a stage first seen is
    added, and a stage no longer there is removed."""
    events = []
    for key, (number, status) in after.items():
        event = {"sha": sha, "milestone": key[0], "stage": number, "name": key[1], "status": status}
        if key not in before:
            events.append({**event, "kind": "added"})
        elif before[key][1] != status:
            events.append({**event, "kind": "status", "from": before[key][1]})
    for key, (number, status) in before.items():
        if key not in after:
            events.append(
                {"sha": sha, "milestone": key[0], "stage": number, "name": key[1], "status": status, "kind": "removed"}
            )
    return events


def _account(note: str) -> str:
    """What a progress note tells beyond its summary, casefolded on one line: the paragraphs after its first, or
    its only one."""
    paragraphs = note.split("\n\n")
    return " ".join(" ".join(paragraphs[1:] or paragraphs).split()).casefold()


def _same_note(a: tuple[int, str], b: tuple[int, str]) -> bool:
    """Whether two progress notes say the same thing: a change of case, spacing or paragraph breaks is not an
    advance, nor is moving or repeating sentences within the note, nor a new summary over the same account."""
    if a[0] != b[0]:
        return False
    text, told, account = (
        [" ".join(note.split()).casefold() for _, note in (a, b)],
        [{_norm(s) for p in note.split("\n\n") for s in sentences(p)} for _, note in (a, b)],
        [_account(note) for _, note in (a, b)],
    )
    if text[0] == text[1] or account[0] == account[1]:
        return True
    # The same sentences, with those that both accounts tell in the same order: the order of events is told.
    order = [list(dict.fromkeys(sentences(note))) for note in account]
    both = set(order[0]) & set(order[1])
    return told[0] == told[1] and [s for s in order[0] if s in both] == [s for s in order[1] if s in both]


SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][)\"'`])\s+")


def sentences(paragraph: str) -> list[str]:
    """The sentences of a paragraph of plain text."""
    return [s for s in SENTENCE_END.split(paragraph) if s]


SIMILAR = 0.5
"""How alike a sentence and one of the note before must be, as difflib's ratio of their words, to be one edited."""
GREW = 0.8
"""The share of a sentence's words, at least 3, that a longer one must keep in one run to be it grown."""


def _word(word: str) -> str:
    """A word as the comparison sees it: without the punctuation around it, and casefolded."""
    return word.strip(".,;:!?()\"'").casefold()


def _norm(sentence: str) -> str:
    """A sentence as a note's sentences are told apart: casefolded, with single spaces."""
    return " ".join(sentence.split()).casefold()


Edit = tuple[list[str], difflib.SequenceMatcher]
"""A sentence gone from a note, as its words, and how a new sentence lines up with it."""


def _edits(new: list[str], gone: list[str]) -> dict[str, Edit]:
    """Which new sentence is an edit of which sentence gone from the note: each pair alike (see SIMILAR and
    GREW), the most alike first, and each sentence in one pair at most. The sentences are given as _norm gives
    them, and their words line up without the punctuation around them."""
    gone_keys = [[_word(w) for w in was.split()] for was in gone]
    pairs = []
    for i, sentence in enumerate(new):
        keys = [_word(w) for w in sentence.split()]
        for j, was in enumerate(gone_keys):
            m = difflib.SequenceMatcher(None, was, keys, autojunk=False)
            alike = m.real_quick_ratio() >= SIMILAR and m.quick_ratio() >= SIMILAR and m.ratio() >= SIMILAR
            grew = len(was) >= 3 and m.find_longest_match().size >= GREW * len(was)
            if alike or grew:
                pairs.append((-m.ratio(), i, j, m))
    edits: dict[str, Edit] = {}
    used: set[int] = set()
    for _, i, j, m in sorted(pairs, key=lambda p: p[:3]):
        if new[i] not in edits and j not in used:
            edits[new[i]] = (gone[j].split(), m)
            used.add(j)
    return edits


def _new_words(words: list[str], edit: Edit | None) -> list[bool]:
    """Which words of a new sentence, as _norm gives it, are new: those an edit changed, its punctuation
    included, or all of them."""
    new = [True] * len(words)
    if edit is not None:
        was, m = edit
        for tag, i1, _, j1, j2 in m.get_opcodes():
            if tag == "equal":
                for k in range(j2 - j1):
                    new[j1 + k] = was[i1 + k] != words[j1 + k]
    # A single old word between two changes, such as "the", reads as part of one change.
    for i in range(1, len(words) - 1):
        if new[i - 1] and new[i + 1]:
            new[i] = True
    return new


def marked(before: str | None, note: str) -> list[list[dict]]:
    """The paragraphs of a progress note, each as runs of its words, with whether each run is new: not in the
    note before it. With no note before it, nothing is new.

    A sentence the note before has, in any paragraph, is old. A new sentence like one that the note no longer has
    is that one edited (see _edits), and the words that changed are new. Any other sentence is new as a whole, so
    the words it shares with the note before by chance, such as "the" or "GPU", don't break it up.
    """
    split = [[sentences(p) for p in text.split("\n\n")] if text is not None else [] for text in (before, note)]
    old = dict.fromkeys(_norm(s) for p in split[0] for s in p)
    now = dict.fromkeys(_norm(s) for p in split[1] for s in p)
    edits = _edits([s for s in now if s not in old], [s for s in old if s not in now])
    paragraphs = []
    for paragraph in split[1]:
        runs: list[dict] = []
        for sentence in paragraph:
            words, key = sentence.split(), _norm(sentence)
            if before is None or key in old:
                marks = [False] * len(words)
            else:
                marks = _new_words(key.split(), edits.get(key))
            for word, new in zip(words, marks, strict=True):
                if runs and runs[-1]["new"] == new:
                    runs[-1]["text"] += " " + word
                else:
                    runs.append({"text": word, "new": new})
        paragraphs.append(runs)
    return paragraphs


def history(root: Path) -> dict:
    """The first-parent commits of HEAD, oldest first, with the tests and the roadmap at each, the changes to
    the stages, and each advance of the progress note.

    A progress note that only rewords the last one in form (its lead, markdown, case, line or paragraph breaks)
    or only changes its summary keeps the commit that made the advance and takes the newer wording. A commit that
    finishes the current milestone can also change that milestone's note, which is no longer the current one: its
    note counts when it differs from the one in the last readable roadmap.

    Each advance holds its note's paragraphs, with what is new since the advance before it in that milestone
    marked (see marked).
    """
    commits = first_parent_log(root)
    if not commits:
        raise SiteError(f"{root} has no commits")
    docs = blobs(root, [f"{c.sha}:{ROADMAP}" for c in commits])
    tests = count_tests(root, [c.sha for c in commits])
    rows, events, notes = [], [], []
    # The stages of the last readable roadmap, to compare the next readable one with.
    stages: StageStates = {}
    # The current milestone and the progress notes of the last readable roadmap, to see a milestone finish.
    was_current: int | None = None
    was_notes: dict[int, str] = {}
    previous_doc: str | None = None
    last_note: tuple[int, str] | None = None

    def record(c: Commit, pr: int | None, note: tuple[int, str]) -> None:
        nonlocal last_note
        if last_note is not None and _same_note(note, last_note):
            notes[-1]["text"] = note[1]
        else:
            notes.append({"sha": c.sha, "date": c.date, "pr": pr, "milestone": note[0], "text": note[1]})
        last_note = note

    for c, doc in zip(commits, docs, strict=True):
        pr, title = pull_request(c.subject, c.body)
        kind, scope, text = describe(title)
        row = {
            "sha": c.sha,
            "date": c.date,
            "subject": c.subject,
            "pr": pr,
            "kind": kind,
            "scope": scope,
            "title": text,
            "tests": tests[c.sha],
            "done": None,
            "total": None,
            # Against the commit just before, so deleting the roadmap and restoring it are changes to it too.
            "roadmap": doc != previous_doc,
        }
        milestones = _parse(doc)
        if milestones is not None:
            now = stage_states(milestones)
            events += _stage_events(c.sha, stages, now)
            stages = now
            row["done"] = sum(status == roadmap.DONE for _, status in now.values())
            row["total"] = len(now)
            number = roadmap.current(milestones).number
            now_notes = roadmap.details(doc).progress
            # The milestones this commit finished, whose notes are no longer the current one.
            for finished in range(was_current, number) if was_current is not None else ():
                note = (finished, now_notes[finished]) if finished in now_notes else None
                # A note the same as the last advance still takes the newer wording (see record).
                if note is not None and (
                    finished not in was_notes
                    or not _same_note(note, (finished, was_notes[finished]))
                    or (last_note is not None and _same_note(note, last_note))
                ):
                    record(c, pr, note)
            was_current, was_notes = number, now_notes
        note = _progress_note(doc, milestones)
        if note is not None:
            record(c, pr, note)
        previous_doc = doc
        rows.append(row)
    for i, note in enumerate(notes):
        before = notes[i - 1] if i and notes[i - 1]["milestone"] == note["milestone"] else None
        note["paragraphs"] = marked(before and before["text"], note["text"])
    return {"commits": rows, "events": events, "progress": notes}


def walked_ref(root: Path, env: Mapping[str, str] | None = None) -> str:
    """The name of what HEAD is, whose history the page shows: its branch, else (HEAD detached) the ref GitHub
    Actions checked out at HEAD, else the short commit hash."""
    env = os.environ if env is None else env
    r = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    name = _text(r.stdout).strip() if r.returncode == 0 else ""
    if name and name != "HEAD":
        return name
    head = _git(root, "rev-parse", "HEAD")
    sha = _text(head.stdout).strip() if head.returncode == 0 else ""
    if env.get("GITHUB_REF_NAME") and sha and env.get("GITHUB_SHA") == sha:
        return env["GITHUB_REF_NAME"]
    short = _git(root, "rev-parse", "--short", "HEAD")
    if short.returncode:
        raise SiteError(f"git rev-parse failed in {root}: {_text(short.stderr).strip()}")
    return _text(short.stdout).strip()


def collect(root: Path, repo: str | None = None, env: Mapping[str, str] | None = None) -> dict:
    """Everything the page shows, from the checkout at root."""
    text = (root / ROADMAP).read_text(encoding="utf-8")
    milestones = roadmap.parse(text)
    info = roadmap.details(text)
    past = history(root)
    head = past["commits"][-1]
    return {
        "built": {"sha": head["sha"], "date": head["date"], "ref": walked_ref(root, env)},
        "repo": repo_url(root, repo, env),
        "roadmap_path": ROADMAP,
        "current": roadmap.current(milestones).number,
        "milestones": [
            {
                "number": m.number,
                "name": m.name,
                "goal": info.goals.get(m.number, ""),
                "progress": info.progress.get(m.number),
                "stages": [
                    {
                        "number": s.number,
                        "name": s.name,
                        "status": s.status,
                        "work": info.cells.get((m.number, s.number), {}).get("Work", ""),
                        "done_when": info.cells.get((m.number, s.number), {}).get("Done when", ""),
                    }
                    for s in m.stages
                ],
            }
            for m in milestones
        ],
        **past,
    }


def inline_json(data: object) -> str:
    """JSON that is safe inside a <script> element: no "<", ">" or "&" outside an escape."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def describe_page(data: dict) -> tuple[str, str]:
    """The page's title and description, for the <head> and for search results."""
    milestones = data["milestones"]
    current = next(m for m in milestones if m["number"] == data["current"])
    stages = [s for m in milestones for s in m["stages"]]
    done = sum(s["status"] == roadmap.DONE for s in stages)
    title = f"SIICL: {current['name']}"
    description = (
        "Progress of SIICL, a Switch 2 compatibility layer for Linux and Windows. "
        f"Now on milestone {current['number']}: "
        f"{current['name']}. The roadmap has {len(milestones)} milestones, numbered from {milestones[0]['number']}, "
        f"and {done} of {len(stages)} stages are done."
    )
    return title, description


def build(root: Path, out: Path, repo: str | None = None, env: Mapping[str, str] | None = None) -> dict:
    """Write the site into out and return the data it shows. env stands in for the environment variables."""
    data = collect(root, repo, env)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(ASSETS.rglob("*")):
        if path.is_file() and path.name != "index.html" and "__pycache__" not in path.parts:
            dest = out / path.relative_to(ASSETS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    title, description = describe_page(data)
    page = (ASSETS / "index.html").read_text(encoding="utf-8")
    page = page.replace("{{title}}", html.escape(title)).replace("{{description}}", html.escape(description))
    (out / "index.html").write_text(page.replace(DATA_MARK, inline_json(data)), encoding="utf-8", newline="\n")
    return data
