"""The roadmap chart: read the stage tables of docs/roadmap.md and draw docs/roadmap.svg.

`siicl roadmap` writes the drawing, and `siicl roadmap --check` reports whether it matches the tables.
tests/test_roadmap.py runs the check, so the drawing changes in the same commit as the tables.
details() and current() read the rest of the document for the progress site (siicl.site).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape

DONE, IN_PROGRESS, PLANNED = "Done", "In progress", "Planned"
STATUSES = (DONE, IN_PROGRESS, PLANNED)
STATUS_CLASS = {DONE: "done", IN_PROGRESS: "progress", PLANNED: "planned"}

TITLE = "Roadmap to parity with the console"


class RoadmapError(ValueError):
    pass


@dataclass(frozen=True)
class Stage:
    number: int
    name: str
    status: str


@dataclass(frozen=True)
class Milestone:
    number: int
    name: str
    stages: tuple[Stage, ...]

    def count(self, status: str) -> int:
        return sum(1 for s in self.stages if s.status == status)


MILESTONE_HEADING = re.compile(r"^## Milestone (\d+): (.+?)\s*$")
STAGE_CELL = re.compile(r"^(\d+)\. (.+)$")


def plain(text: str) -> str:
    """Markdown cell text as plain text: links keep their text, and code and emphasis lose their marks."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.replace("\\|", "|")
    return re.sub(r"[`*]", "", text).strip()


def _sentence_case(name: str) -> str:
    return name[:1].upper() + name[1:]


def _cells(line: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", line.strip())
    if len(parts) < 3 or parts[0].strip() or parts[-1].strip():
        raise RoadmapError(f"not a table row: {line!r}")
    return [p.strip() for p in parts[1:-1]]


@dataclass(frozen=True)
class Details:
    """The text of a roadmap around the stage statuses. Each part holds what the document has, and no more."""

    goals: dict[int, str]
    """Milestone number: its goal, from the table under `## Milestones`."""
    cells: dict[tuple[int, int], dict[str, str]]
    """(milestone number, stage number): the stage row's cells as plain text, by column name."""
    progress: dict[int, str]
    """Milestone number: what its progress note says about the sample, as plain text (see note_text)."""


PROGRESS_LEAD = "Progress on the sample:"
# Older versions of the roadmap gave a milestone's progress on the sample at the end of its `Status:` paragraph.
STATUS_LEAD = "Status:"
OLD_SAMPLE_LEAD = re.compile(r"\bOn the sample,\s*")
RULE_CELL = re.compile(r":?-+:?")
# A line that ends a progress note: a heading, a table row, a list item or a thematic break.
NOTE_END = re.compile(r"^ {0,3}(?:#{1,6}(?:[ \t]|$)|\||[-*+][ \t]|\d+[.)][ \t]|(?:[-*_][ \t]*){3,}$)")
# A line that ends a paragraph of the note with no blank line before it: the same, except that, as in Markdown,
# only an ordered list that starts at 1 interrupts a paragraph.
PARAGRAPH_END = re.compile(r"^ {0,3}(?:#{1,6}(?:[ \t]|$)|\||[-*+][ \t]|1[.)][ \t]|(?:[*_][ \t]*){3,}$)")
# A line under a paragraph that makes it a heading.
SETEXT_UNDERLINE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")


def sample_text(paragraph: str) -> str | None:
    """What a progress paragraph says about the sample, as plain text in sentence case on one line, or None.

    The roadmap has written it in two forms: `Progress on the sample: the game starts.`, and earlier
    `Status: stage 1 is done. On the sample, the game starts.`, whose text about the sample follows
    "On the sample,".
    """
    if paragraph.startswith(PROGRESS_LEAD):
        text = paragraph[len(PROGRESS_LEAD) :]
    elif paragraph.startswith(STATUS_LEAD) and (m := OLD_SAMPLE_LEAD.search(paragraph)):
        text = paragraph[m.end() :]
    else:
        return None
    text = " ".join(plain(text).split())
    return _sentence_case(text) if text else None


def note_text(paragraphs: list[str]) -> str | None:
    """A progress note as plain text, or None when its first paragraph says nothing about the sample.

    The note is its progress paragraph (see sample_text), which sums up how far the boot gets, and the
    paragraphs after it up to the next heading, table, list or thematic break, which give the account. A note in
    the older form is its Status: paragraph alone. Each paragraph is on one line, and a blank line separates them.
    """
    summary = sample_text(paragraphs[0])
    if summary is None:
        return None
    account = (" ".join(plain(p).split()) for p in paragraphs[1:])
    return "\n\n".join([summary, *filter(None, account)])


def details(text: str) -> Details:
    """The goals, stage cells and progress notes of a roadmap document.

    Unlike parse, this never raises: it reads old forms of the document too, and skips a row or a table it
    can't read.
    """
    goals: dict[int, str] = {}
    cells: dict[tuple[int, int], dict[str, str]] = {}
    progress: dict[int, str] = {}
    section: int | str | None = None
    in_stages = False
    header: list[str] | None = None
    # The lines of the paragraph being read, and the paragraphs of the progress note it belongs to.
    paragraph: list[str] | None = None
    note: list[str] | None = None

    def finish_note() -> None:
        nonlocal note
        if isinstance(section, int) and note and (found := note_text(note)):
            progress.setdefault(section, found)
        note = None

    for line in [*text.splitlines(), ""]:
        if paragraph is not None:
            # An underlined paragraph is a heading, before which the note ends.
            if SETEXT_UNDERLINE.match(line):
                paragraph = None
                finish_note()
                continue
            # A heading, table row or list item ends the paragraph without a blank line before it, and is read
            # below as what it is.
            if line.strip() and not PARAGRAPH_END.match(line):
                paragraph.append(line.strip())
                continue
            note.append(" ".join(paragraph))
            paragraph = None
            # The older form's note is its Status: paragraph alone.
            if note[0].startswith(STATUS_LEAD):
                finish_note()
        if note is not None:
            if not line.strip():
                continue
            if not NOTE_END.match(line) and not line.startswith((PROGRESS_LEAD, STATUS_LEAD)):
                paragraph = [line.strip()]
                continue
            finish_note()
        if line.startswith("## "):
            m = MILESTONE_HEADING.match(line)
            section = int(m.group(1)) if m else "milestones" if line.strip() == "## Milestones" else None
            in_stages, header = False, None
            continue
        if line.startswith("### "):
            in_stages, header = line.strip() == "### Stages", None
            continue
        if isinstance(section, int) and line.startswith((PROGRESS_LEAD, STATUS_LEAD)):
            paragraph, note, header = [line.strip()], [], None
            continue
        if not line.startswith("|"):
            header = None
            continue
        try:
            row = _cells(line)
        except RoadmapError:
            continue
        if header is None:
            header = row
            continue
        if all(RULE_CELL.fullmatch(c) for c in row) or len(row) != len(header):
            continue
        m = STAGE_CELL.match(plain(row[0]))
        if not m:
            continue
        if section == "milestones":
            goals[int(m.group(1))] = plain(row[header.index("Goal")] if "Goal" in header else row[-1])
        elif isinstance(section, int) and in_stages:
            cells[(section, int(m.group(1)))] = {name: plain(cell) for name, cell in zip(header, row, strict=True)}
    finish_note()
    return Details(goals, cells, progress)


def current(milestones: list[Milestone]) -> Milestone:
    """The milestone the work is on: the first with a stage in progress, else the first with a stage not done."""
    for m in milestones:
        if m.count(IN_PROGRESS):
            return m
    for m in milestones:
        if m.count(DONE) < len(m.stages):
            return m
    return milestones[-1]


def parse(text: str) -> list[Milestone]:
    """The milestones and stages of a roadmap document.

    A milestone is a `## Milestone N: name` heading. Its stages are the rows of the table under its
    `### Stages` heading: the first column is `N. name` and the last is the status.
    """
    milestones: list[Milestone] = []
    current: tuple[int, str] | None = None
    stages: list[Stage] = []
    in_stages = False
    header: list[str] | None = None

    def finish() -> None:
        if current is None:
            return
        number, name = current
        if not stages:
            raise RoadmapError(f"milestone {number} has no stage table under a '### Stages' heading")
        milestones.append(Milestone(number, name, tuple(stages)))

    for lineno, line in enumerate(text.splitlines(), 1):
        if line.startswith("## "):
            finish()
            m = MILESTONE_HEADING.match(line)
            current = (int(m.group(1)), _sentence_case(plain(m.group(2)))) if m else None
            stages, in_stages, header = [], False, None
            continue
        if current is None:
            continue
        if line.startswith("### "):
            in_stages = line.strip() == "### Stages"
            continue
        if not in_stages or not line.startswith("|"):
            continue
        cells = _cells(line)
        if header is None:
            header = cells
            if header[0] != "Stage" or header[-1] != "Status":
                raise RoadmapError(f"line {lineno}: a stage table's first column is 'Stage' and its last is 'Status'")
            continue
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        if len(cells) != len(header):
            raise RoadmapError(f"line {lineno}: {len(cells)} cells in a table of {len(header)} columns")
        m = STAGE_CELL.match(cells[0])
        if not m:
            raise RoadmapError(f"line {lineno}: the stage cell {cells[0]!r} is not of the form 'N. name'")
        number = int(m.group(1))
        if number != len(stages) + 1:
            raise RoadmapError(f"line {lineno}: stage {number} of milestone {current[0]} follows stage {len(stages)}")
        status = cells[-1]
        if status not in STATUSES:
            raise RoadmapError(f"line {lineno}: unknown status {status!r}; use one of {', '.join(STATUSES)}")
        stages.append(Stage(number, plain(m.group(2)), status))
    finish()

    if not milestones:
        raise RoadmapError("no '## Milestone N: name' headings")
    for i, m in enumerate(milestones):
        if m.number != i:
            raise RoadmapError(f"milestone {m.number} follows milestone {i - 1}; number them from 0 in order")
    return milestones


# Layout, in pixels.
WIDTH = 880
PAD = 24
TRACK_X = 268
TRACK_W = 492
BAR_H = 24
GAP = 2
ROW_H = 44
NOTE_H = 18
FIGURE_X = WIDTH - PAD

# Colours: blue ramp steps from the dataviz reference palette, checked as an ordinal ramp
# (`validate_palette.js --ordinal`) on each surface. Planned is the step nearest the surface.
STYLE = """
svg { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.surface { fill: #ffffff; stroke: rgba(11, 11, 11, 0.10); }
.ink { fill: #191919; }
.ink2 { fill: #666666; }
.done { fill: #0f4a96; }
.progress { fill: #2370cd; }
.planned { fill: #84b9f3; }
.num { font-variant-numeric: tabular-nums; }
.hit { fill: transparent; }
.seg:hover .mark { opacity: 0.8; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #191919; stroke: rgba(255, 255, 255, 0.10); }
  .ink { fill: #efefef; }
  .ink2 { fill: #9c9c9c; }
  .done { fill: #b6d5f8; }
  .progress { fill: #338ced; }
  .planned { fill: #0f4a96; }
}
"""


def _text_width(text: str, size: float) -> float:
    """An estimate of the width of text in a system sans-serif face, for placing labels."""
    em = 0.0
    for c in text:
        if c.isupper():
            em += 0.66
        elif c in " .,:;()|'":
            em += 0.28
        elif c in "ijlrtf":
            em += 0.32
        elif c in "mw":
            em += 0.8
        else:
            em += 0.54
    return em * size


def _stage_ref(m: Milestone, s: Stage) -> str:
    return f"milestone {m.number}, stage {s.number} ({s.name})"


def summary(milestones: list[Milestone]) -> str:
    total = sum(len(m.stages) for m in milestones)
    done = sum(m.count(DONE) for m in milestones)
    text = f"{done} of {total} stages done."
    current = [_stage_ref(m, s) for m in milestones for s in m.stages if s.status == IN_PROGRESS]
    if current:
        text += " In progress: " + "; ".join(current) + "."
    return text


def _description(milestones: list[Milestone]) -> str:
    parts = []
    for m in milestones:
        part = f"Milestone {m.number}, {m.name}: {m.count(DONE)} of {len(m.stages)} stages done"
        if n := m.count(IN_PROGRESS):
            part += f", {n} in progress"
        parts.append(part + ".")
    return " ".join(parts)


def render_svg(milestones: list[Milestone]) -> str:
    """The chart: one row for each milestone, one block for each stage, shaded by status."""
    body: list[str] = []

    def text(x: float, y: float, content: str, cls: str, size: int, *, weight: int = 400, anchor: str = "start"):
        attrs = f'x="{x:g}" y="{y:g}" class="{cls}" font-size="{size}"'
        if weight != 400:
            attrs += f' font-weight="{weight}"'
        if anchor != "start":
            attrs += f' text-anchor="{anchor}"'
        body.append(f"  <text {attrs}>{escape(content)}</text>")

    text(PAD, 40, TITLE, "ink", 16, weight=600)
    text(PAD, 62, summary(milestones), "ink2", 13)

    x = PAD
    for status in STATUSES:
        body.append(f'  <rect x="{x}" y="80" width="12" height="12" rx="3" class="{STATUS_CLASS[status]}"/>')
        text(x + 18, 90.5, status, "ink2", 12)
        x += 18 + round(_text_width(status, 12)) + 20

    y = 112
    for m in milestones:
        bar_y = y + 4
        text(PAD, bar_y + 16.5, str(m.number), "ink2 num", 13)
        text(PAD + 20, bar_y + 16.5, m.name, "ink", 13, weight=500)
        n = len(m.stages)
        w = (TRACK_W - GAP * (n - 1)) / n
        for i, s in enumerate(m.stages):
            sx = TRACK_X + i * (w + GAP)
            label = f"Milestone {m.number}, stage {s.number}: {s.name}. {s.status}."
            body.append('  <g class="seg">')
            body.append(f"    <title>{escape(label)}</title>")
            body.append(
                f'    <rect class="hit" x="{sx - GAP / 2:.1f}" y="{y:g}" width="{w + GAP:.1f}" height="{BAR_H + 8}"/>'
            )
            body.append(
                f'    <rect class="mark {STATUS_CLASS[s.status]}" x="{sx:.1f}" y="{bar_y:g}" '
                f'width="{w:.1f}" height="{BAR_H}" rx="4"/>'
            )
            body.append("  </g>")
        figure = f"{m.count(DONE)} of {n}"
        text(FIGURE_X, bar_y + 16.5, figure, "ink2 num", 13, anchor="end")
        current = [s for s in m.stages if s.status == IN_PROGRESS]
        if current:
            note = "In progress: " + "; ".join(f"{s.number}. {s.name}" for s in current)
            first = current[0].number - 1
            nx = TRACK_X + first * (w + GAP)
            nx = min(nx, TRACK_X + TRACK_W - _text_width(note, 11))
            text(round(max(nx, TRACK_X)), bar_y + BAR_H + 15, note, "ink2", 11)
            y += NOTE_H
        y += ROW_H

    text(PAD, y + 14, "Drawn by siicl roadmap from the stage tables in docs/roadmap.md.", "ink2", 11)
    height = y + 34

    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
        f'  <title id="title">{escape(TITLE)}</title>',
        f'  <desc id="desc">{escape(summary(milestones) + " " + _description(milestones))}</desc>',
        f"  <style>{STYLE}  </style>",
        f'  <rect class="surface" x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8"/>',
    ]
    return "\n".join([*head, *body, "</svg>"]) + "\n"
