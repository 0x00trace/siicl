import xml.etree.ElementTree as ET

import pytest

from siicl import cli, paths, roadmap

SVG = "{http://www.w3.org/2000/svg}"

DOC = """# Roadmap

Text before the milestones.

## Parity

| Stage | Not a milestone | Status |
|---|---|---|
| 1. Ignored | x | Unknown |

## Milestone 0: groundwork

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Readers | Read a \\| b | Tests | Done |
| 2. The `scan` command | [Scan](scan.md) | Tests | In progress |

## Milestone 1: the first frame

### What "done" means

| Stage | Not the stage table |
|---|---|
| 9. x | y |

### Stages

| Stage | Work | Status |
|:---|---|---:|
| 1. Loader <&> | Place the modules | Planned |

### Risks

- None.
"""


def test_parse_reads_milestones_and_stages():
    ms = roadmap.parse(DOC)
    assert [(m.number, m.name) for m in ms] == [(0, "Groundwork"), (1, "The first frame")]
    assert ms[0].stages == (
        roadmap.Stage(1, "Readers", roadmap.DONE),
        roadmap.Stage(2, "The scan command", roadmap.IN_PROGRESS),
    )
    assert ms[1].stages == (roadmap.Stage(1, "Loader <&>", roadmap.PLANNED),)
    assert roadmap.summary(ms) == "1 of 3 stages done. In progress: milestone 0, stage 2 (The scan command)."


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("| Planned |", "| Started |", "unknown status 'Started'"),
        ("| 1. Loader", "| 2. Loader", "stage 2 of milestone 1 follows stage 0"),
        ("Milestone 1: the first", "Milestone 2: the first", "milestone 2 follows milestone 0"),
        ("| Stage | Work | Status |", "| Stage | Work | State |", "its last is 'Status'"),
        ("| 1. Loader <&>", "| Loader <&>", "not of the form 'N. name'"),
        ("| Place the modules |", "| Place | the modules |", "4 cells in a table of 3 columns"),
        (
            "### Stages\n\n| Stage | Work | Status |",
            "### Plan\n\n| Stage | Work | Status |",
            "milestone 1 has no stage",
        ),
    ],
)
def test_parse_refuses_a_table_it_cannot_read(old, new, message):
    assert old in DOC
    with pytest.raises(roadmap.RoadmapError, match=message):
        roadmap.parse(DOC.replace(old, new))


def test_svg_draws_one_block_for_each_stage():
    root = ET.fromstring(roadmap.render_svg(roadmap.parse(DOC)))
    marks = [r for r in root.iter(SVG + "rect") if "mark" in r.get("class", "").split()]
    assert [m.get("class") for m in marks] == ["mark done", "mark progress", "mark planned"]
    titles = [g.find(SVG + "title").text for g in root.iter(SVG + "g")]
    assert titles == [
        "Milestone 0, stage 1: Readers. Done.",
        "Milestone 0, stage 2: The scan command. In progress.",
        "Milestone 1, stage 1: Loader <&>. Planned.",
    ]
    texts = [t.text for t in root.iter(SVG + "text")]
    assert "In progress: 2. The scan command" in texts
    assert ["1 of 2", "0 of 1"] == [t for t in texts if t and t.endswith(("of 2", "of 1"))]
    assert root.find(SVG + "desc").text.endswith(
        "Milestone 0, Groundwork: 1 of 2 stages done, 1 in progress. Milestone 1, The first frame: 0 of 1 stages done."
    )


def test_cli_writes_and_checks_the_drawing(tmp_path, capsys):
    doc, out = tmp_path / "roadmap.md", tmp_path / "roadmap.svg"
    doc.write_text(DOC, encoding="utf-8")
    args = ["roadmap", "--doc", str(doc), "--out", str(out)]
    assert cli.main([*args, "--check"]) == 1
    assert cli.main(args) == 0
    assert cli.main([*args, "--check"]) == 0
    doc.write_text(DOC.replace("| Planned |", "| Done |"), encoding="utf-8")
    capsys.readouterr()
    assert cli.main([*args, "--check"]) == 1
    assert "does not match" in capsys.readouterr().err
    doc.write_text(DOC.replace("| Planned |", "| Started |"), encoding="utf-8")
    assert cli.main(args) == 1
    assert "unknown status" in capsys.readouterr().err


def test_docs_roadmap_svg_matches_the_stage_tables():
    docs = paths.project_root() / "docs"
    drawn = roadmap.render_svg(roadmap.parse((docs / "roadmap.md").read_text(encoding="utf-8")))
    assert drawn == (docs / "roadmap.svg").read_text(encoding="utf-8"), (
        "docs/roadmap.svg does not match the stage tables in docs/roadmap.md. Run: uv run siicl roadmap"
    )


def test_details_reads_goals_cells_and_progress():
    milestones = "## Milestones\n\n| Milestone | Goal |\n|---|---|\n| [0. Groundwork](#m0) | Read the `dump` |\n"
    milestones += "| [1. The first frame](#m1) | Show it |\n"
    progress = "### Stages\n\nProgress on the sample: the game\nstarts its *engine*.\n\n| Stage | Work | Status |"
    doc = DOC.replace("Text before the milestones.", milestones).replace(
        "### Stages\n\n| Stage | Work | Status |", progress
    )
    d = roadmap.details(doc)
    assert d.goals == {0: "Read the dump", 1: "Show it"}
    assert d.cells[(0, 1)] == {"Stage": "1. Readers", "Work": "Read a | b", "Done when": "Tests", "Status": "Done"}
    assert d.cells[(0, 2)]["Work"] == "Scan"
    assert d.cells[(1, 1)] == {"Stage": "1. Loader <&>", "Work": "Place the modules", "Status": "Planned"}
    assert (1, 9) not in d.cells
    assert d.progress == {1: "The game starts its engine."}


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        ("Progress on the sample: the game\nstarts its *engine*.", "The game starts its engine."),
        ("Status: stage 1 is done. On the sample, the game\nstarts its `engine`.", "The game starts its engine."),
        ("Status: stages 1 and 2 are done.", None),
    ],
)
def test_details_reads_the_progress_paragraph_in_both_forms(paragraph, expected):
    doc = DOC.replace(
        "### Stages\n\n| Stage | Work | Status |", f"### Stages\n\n{paragraph}\n\n| Stage | Work | Status |"
    )
    assert roadmap.details(doc).progress == ({1: expected} if expected else {})


def test_details_ends_a_progress_paragraph_at_a_heading():
    # A heading straight after the paragraph, with no blank line between them, is still a heading.
    doc = DOC.replace(
        "### Stages\n\n| Stage | Work | Status |",
        "Progress on the sample: the game\nstarts.\n### Stages\n\n| Stage | Work | Status |",
    ).replace(
        "| In progress |\n\n## Milestone 1", "| In progress |\n\nProgress on the sample: it reads.\n## Milestone 1"
    )
    d = roadmap.details(doc)
    assert d.progress == {0: "It reads.", 1: "The game starts."}
    assert d.cells[(1, 1)]["Work"] == "Place the modules"
    assert (1, 9) not in d.cells


def test_details_reads_a_progress_note_of_several_paragraphs():
    note = "Progress on the sample: the game\nstarts.\n\nIt opens the *display*.\nIt draws.\n\n"
    note += "It stops at the [camera](c.md).\n\n"
    doc = DOC.replace("### Stages\n\n| Stage | Work | Status |", f"### Stages\n\n{note}| Stage | Work | Status |")
    d = roadmap.details(doc)
    assert d.progress == {1: "The game starts.\n\nIt opens the display. It draws.\n\nIt stops at the camera."}
    assert d.cells[(1, 1)]["Work"] == "Place the modules"


@pytest.mark.parametrize("after", ["### Risks\n\nNot the note.\n", "- Not the note.\n", "1. Not the note.\n", ""])
def test_details_ends_a_progress_note_at_a_heading_a_list_or_the_end(after):
    doc = "## Milestone 0: groundwork\n\nProgress on the sample: it reads.\n\nIt scans.\n\n" + after
    assert roadmap.details(doc).progress == {0: "It reads.\n\nIt scans."}


def test_details_ends_a_progress_note_at_a_table_right_after_it():
    note = "Progress on the sample: it reads.\n\nIt scans.\n"
    doc = DOC.replace("### Stages\n\n| Stage | Work | Status |", f"### Stages\n\n{note}| Stage | Work | Status |")
    d = roadmap.details(doc)
    assert d.progress == {1: "It reads.\n\nIt scans."}
    assert d.cells[(1, 1)]["Work"] == "Place the modules"


def test_details_reads_a_wrapped_line_that_starts_with_a_number_as_text():
    # Only an ordered list that starts at 1 interrupts a paragraph; after a blank line any list ends the note.
    doc = "## Milestone 0: groundwork\n\nProgress on the sample: it answers command\n212. It draws.\n\nIt waits\n"
    doc += "for command\n7) It scans.\n1. Not the note.\n"
    assert roadmap.details(doc).progress == {
        0: "It answers command 212. It draws.\n\nIt waits for command 7) It scans."
    }


def test_details_reads_an_older_status_note_as_one_paragraph():
    doc = "## Milestone 0: groundwork\n\nStatus: stage 1 is done. On the sample, it reads.\n\nSpeed is no goal.\n"
    assert roadmap.details(doc).progress == {0: "It reads."}


@pytest.mark.parametrize(
    "after", ["Speed\n---\n\nNot the note.\n", "Speed\n===\nNot the note.\n", "---\n\nNot the note.\n"]
)
def test_details_ends_a_progress_note_at_an_underlined_heading_or_a_break(after):
    doc = "## Milestone 0: groundwork\n\nProgress on the sample: it reads.\n\nIt scans.\n\n" + after
    assert roadmap.details(doc).progress == {0: "It reads.\n\nIt scans."}


def test_details_reads_what_parse_refuses():
    assert roadmap.details(DOC.replace("| Planned |", "| Started |")).cells[(1, 1)]["Status"] == "Started"
    assert roadmap.details("") == roadmap.Details({}, {}, {})


def test_current_is_the_first_milestone_in_progress_or_not_done():
    assert roadmap.current(roadmap.parse(DOC)).number == 0
    assert roadmap.current(roadmap.parse(DOC.replace("| In progress |", "| Done |"))).number == 1
    done = DOC.replace("| In progress |", "| Done |").replace("| Planned |", "| Done |")
    assert roadmap.current(roadmap.parse(done)).number == 1
