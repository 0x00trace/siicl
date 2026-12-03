"""The progress site: the walk over the history of a synthetic repository, and the page it writes."""

import json
import os
import re
import shutil
import subprocess

import pytest

from siicl import cli, paths, roadmap, site

# The site is built from the git history, so its tests build repositories with git.
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

REPO = "https://example.com/owner/siicl"
DATA = re.compile(r'<script type="application/json" id="siicl-data">(.*?)</script>', re.DOTALL)
URL = re.compile(r"https?://[^\s\"'<>)]+")
NAMESPACES = {"http://www.w3.org/2000/svg"}


def roadmap_doc(readers, scanner, loader, progress, window=None, work="Read the [format](format.md)"):
    """A roadmap in the form siicl roadmap reads, with the given statuses."""
    window_row = f"| 2. Window | Show the image | A window opens | {window} |\n" if window else ""
    return f"""# Roadmap

## Milestones

| Milestone | Goal |
|---|---|
| [0. Groundwork](#milestone-0-groundwork) | Read the files |
| [1. The first frame](#milestone-1-the-first-frame) | Show the first frame |

## Milestone 0: groundwork

### Stages

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Readers | {work} | Tests read synthetic files | {readers} |
| 2. Scanner | Scan the `code` | Tests scan it | {scanner} |

## Milestone 1: the first frame

### Stages

Progress on the sample: {progress}

| Stage | Work | Done when | Status |
|---|---|---|---|
| 1. Loader | Load the modules | The first instruction runs | {loader} |
{window_row}"""


OLD_ROADMAP = """# Roadmap

## Milestone 1: the first frame

### Stages

| Stage | Work | Done when |
|---|---|---|
| 1. Loader | Load the modules | The first instruction runs |
"""


def milestones_doc(*milestones):
    """A roadmap of milestones numbered from 0, each given as (its progress note or None, [(stage, status)])."""
    parts = ["# Roadmap\n"]
    for number, (progress, stages) in enumerate(milestones):
        parts.append(f"## Milestone {number}: part {number}\n\n### Stages\n")
        if progress:
            parts.append(f"Progress on the sample: {progress}\n")
        rows = "".join(f"| {i}. {name} | Work | Done | {status} |\n" for i, (name, status) in enumerate(stages, 1))
        parts.append("| Stage | Work | Done when | Status |\n|---|---|---|---|\n" + rows)
    return "\n".join(parts)


TESTS_A = "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n"
TESTS_B = (
    "import pytest\n\n\ndef helper():\n    pass\n\n\ndef test_x():\n    pass\n\n\n"
    "async def test_y():\n    pass\n\n\nclass TestThing:\n    def test_method(self):\n        pass\n"
)


class Repo:
    """A git repository in a temporary folder, with one commit a day from 2026-01-01, at noon in UTC-6."""

    def __init__(self, root):
        self.root = root
        self.day = 0
        root.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args, date=None):
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        if date:
            env |= {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        return subprocess.run(["git", *args], cwd=self.root, env=env, check=True, capture_output=True, text=True).stdout

    def next_date(self):
        self.day += 1
        return f"2026-01-{self.day:02d}T12:00:00-06:00"

    def commit(self, message, files):
        for path, text in files.items():
            target = self.root / path
            if text is None:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message, date=self.next_date())
        return self.git("rev-parse", "HEAD").strip()

    def merge(self, branch, subject, body):
        self.git("merge", "-q", "--no-ff", "-m", subject, "-m", body, branch, date=self.next_date())
        return self.git("rev-parse", "HEAD").strip()


@pytest.fixture
def repo(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit("chore: initial commit", {"tests/test_a.py": TESTS_A, "README.md": "x\n"})
    r.commit("docs: add an old roadmap (#1)", {"docs/roadmap.md": OLD_ROADMAP})
    r.commit(
        "docs(roadmap): plan the milestones (#2)",
        {
            "docs/roadmap.md": roadmap_doc("Done", "In progress", "Planned", "the game starts."),
            "tests/test_b.py": TESTS_B,
            "tests/notes.txt": "def test_not_python():\n",
        },
    )
    r.git("checkout", "-q", "-b", "x/y")
    r.commit(
        "feat(scan): finish the scanner",
        {
            "docs/roadmap.md": roadmap_doc(
                "Done", "Done", "In progress", "the game starts and stops at its first call."
            ),
            "tests/test_b.py": TESTS_B + "\n\ndef test_z():\n    pass\n",
        },
    )
    r.git("checkout", "-q", "main")
    r.merge("x/y", "Merge pull request #3 from x/y", "feat(scan): finish the scanner")
    r.commit(
        "fix(loader): a broken table (#4)",
        {
            "docs/roadmap.md": roadmap_doc("Done", "Done", "Started", "the game starts and stops at its first call."),
            "tests/test_a.py": None,
        },
    )
    r.commit(
        "feat(loader): load the modules (#5)",
        {
            "docs/roadmap.md": roadmap_doc(
                "Done", "Done", "Done", "the game starts and stops at its first call.", window="Planned"
            ),
        },
    )
    return r


def test_history_reads_each_first_parent_commit(repo):
    commits = site.history(repo.root)["commits"]
    assert [(c["pr"], c["kind"], c["scope"], c["title"]) for c in commits] == [
        (None, "Chore", None, "Initial commit"),
        (1, "Docs", None, "Add an old roadmap"),
        (2, "Docs", "roadmap", "Plan the milestones"),
        (3, "Feature", "scan", "Finish the scanner"),
        (4, "Fix", "loader", "A broken table"),
        (5, "Feature", "loader", "Load the modules"),
    ]
    assert [c["date"] for c in commits] == [f"2026-01-{d:02d}T12:00:00-06:00" for d in (1, 2, 3, 5, 6, 7)]
    assert [c["tests"] for c in commits] == [2, 2, 5, 6, 4, 4]
    # The old roadmap has no status column, and #4 has a status the parser refuses: no stage data for either.
    assert [(c["done"], c["total"]) for c in commits] == [
        (None, None),
        (None, None),
        (1, 3),
        (2, 3),
        (None, None),
        (3, 4),
    ]
    assert [c["roadmap"] for c in commits] == [False, True, True, True, True, True]


def test_history_records_how_the_stages_changed(repo):
    past = site.history(repo.root)
    shas = [c["sha"] for c in past["commits"]]
    seen = [
        (shas.index(e["sha"]), e["kind"], e["milestone"], e["stage"], e["name"], e.get("from"), e["status"])
        for e in past["events"]
    ]
    assert seen == [
        (2, "added", 0, 1, "Readers", None, "Done"),
        (2, "added", 0, 2, "Scanner", None, "In progress"),
        (2, "added", 1, 1, "Loader", None, "Planned"),
        (3, "status", 0, 2, "Scanner", "In progress", "Done"),
        (3, "status", 1, 1, "Loader", "Planned", "In progress"),
        (5, "status", 1, 1, "Loader", "In progress", "Done"),
        (5, "added", 1, 2, "Window", None, "Planned"),
    ]


def test_history_records_each_change_to_the_progress_paragraph(repo):
    past = site.history(repo.root)
    shas = [c["sha"] for c in past["commits"]]
    # At #2 the current milestone is 0, which has no progress note: the note of milestone 1 counts from #3, when
    # milestone 1 is current.
    assert [(shas.index(p["sha"]), p["pr"], p["milestone"], p["text"]) for p in past["progress"]] == [
        (3, 3, 1, "The game starts and stops at its first call."),
    ]


def status_doc(status, sample=None):
    """A roadmap in the older form, whose Status: paragraph ends with the progress on the sample."""
    paragraph = f"Status: {status}" + (f" On the sample, {sample}" if sample else "")
    return f"""# Roadmap

## Milestone 1: the game shows its first frame

### Stages

{paragraph}

| Stage | Work | Done when |
|---|---|---|
| 1. Loader | Load the modules | The first instruction runs |
"""


def test_history_reads_the_progress_paragraph_in_both_forms(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit("docs: plan milestone 1", {"docs/roadmap.md": status_doc("nothing is done yet.")})
    r.commit("feat(loader): load the modules (#1)", {"docs/roadmap.md": status_doc("stage 1 is done.", "rtld runs.")})
    r.commit(
        "feat(kernel): run the threads (#2)",
        {"docs/roadmap.md": status_doc("stages 1 and 2 are done.", "the game starts\nand stops at its *first* call.")},
    )
    r.commit(
        "docs: count the stages (#3)",
        {"docs/roadmap.md": status_doc("stages 1 to 3 are done.", "the game starts and stops at its first call.")},
    )
    # The same text about the sample in the newer form, with other markdown and line breaks: no advance.
    r.commit(
        "docs(roadmap): plan the milestones (#4)",
        {"docs/roadmap.md": roadmap_doc("Done", "Done", "Planned", "the game starts\nand stops at its `first` call.")},
    )
    r.commit(
        "feat(gfx): open the display (#5)",
        {"docs/roadmap.md": roadmap_doc("Done", "Done", "In progress", "the game starts and opens the display.")},
    )
    progress = site.history(r.root)["progress"]
    assert [(p["pr"], p["milestone"], p["text"]) for p in progress] == [
        (1, 1, "Rtld runs."),
        (2, 1, "The game starts and stops at its first call."),
        (5, 1, "The game starts and opens the display."),
    ]


def test_a_reworded_progress_note_keeps_its_advance_and_takes_the_new_words(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit("docs: plan (#1)", {"docs/roadmap.md": roadmap_doc("Done", "Done", "Planned", "the game STARTS.")})
    r.commit("docs: reword (#2)", {"docs/roadmap.md": roadmap_doc("Done", "Done", "Planned", "the game  starts.")})
    progress = site.history(r.root)["progress"]
    assert [(p["pr"], p["text"]) for p in progress] == [(1, "The game starts.")]


def test_a_summary_over_the_same_account_keeps_its_advance_and_takes_the_new_words(tmp_path):
    r = Repo(tmp_path / "repo")
    doc = lambda note: roadmap_doc("Done", "Done", "In progress", note)  # noqa: E731
    r.commit("feat: start (#1)", {"docs/roadmap.md": doc("the game starts. It opens the display.")})
    # The same account, now in two paragraphs under a summary: no advance.
    r.commit(
        "docs: sum it up (#2)",
        {"docs/roadmap.md": doc("it shows the display.\n\nThe game starts.\n\nIt opens the display.")},
    )
    # A new summary alone is no advance either.
    r.commit(
        "docs: sum it up again (#3)",
        {"docs/roadmap.md": doc("it opens the display.\n\nThe game starts.\n\nIt opens the display.")},
    )
    r.commit(
        "feat: draw (#4)",
        {"docs/roadmap.md": doc("it draws.\n\nThe game starts.\n\nIt opens the display. It draws a frame.")},
    )
    progress = site.history(r.root)["progress"]
    assert [(p["pr"], p["text"]) for p in progress] == [
        (1, "It opens the display.\n\nThe game starts.\n\nIt opens the display."),
        (4, "It draws.\n\nThe game starts.\n\nIt opens the display. It draws a frame."),
    ]


def test_moving_sentences_between_summary_and_account_is_no_advance(tmp_path):
    r = Repo(tmp_path / "repo")
    doc = lambda note: roadmap_doc("Done", "Done", "In progress", note)  # noqa: E731
    r.commit("feat: start (#1)", {"docs/roadmap.md": doc("it starts. It draws.\n\nThe game starts.")})
    r.commit("docs: move a sentence (#2)", {"docs/roadmap.md": doc("it starts.\n\nIt draws. The game starts.")})
    r.commit("docs: move one back (#3)", {"docs/roadmap.md": doc("it starts. The game starts.\n\nIt draws.")})
    # A sentence of the account repeated in the summary is no advance either.
    r.commit("docs: repeat one (#4)", {"docs/roadmap.md": doc("it starts. It draws.\n\nThe game starts. It draws.")})
    progress = site.history(r.root)["progress"]
    assert [(p["pr"], p["text"]) for p in progress] == [(1, "It starts. It draws.\n\nThe game starts. It draws.")]


def test_reordering_the_account_is_an_advance(tmp_path):
    r = Repo(tmp_path / "repo")
    doc = lambda note: roadmap_doc("Done", "Done", "In progress", note)  # noqa: E731
    r.commit("feat: start (#1)", {"docs/roadmap.md": doc("it starts.\n\nThe game waits. The title appears.")})
    r.commit("fix: reorder (#2)", {"docs/roadmap.md": doc("it starts.\n\nThe title appears. The game waits.")})
    progress = site.history(r.root)["progress"]
    assert [p["pr"] for p in progress] == [1, 2]


def test_finishing_a_milestone_takes_its_new_summary_over_the_same_account(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit(
        "feat: start (#1)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it starts.", [("B", "In progress")]), (None, [("C", "Planned")])
            )
        },
    )
    r.commit(
        "feat: finish (#2)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it runs.\n\nIt starts.", [("B", "Done")]), (None, [("C", "Planned")])
            )
        },
    )
    progress = site.history(r.root)["progress"]
    assert [(p["pr"], p["milestone"], p["text"]) for p in progress] == [(1, 1, "It runs.\n\nIt starts.")]


def test_each_advance_marks_what_is_new_in_it(tmp_path):
    r = Repo(tmp_path / "repo")
    doc = lambda note: roadmap_doc("Done", "Done", "In progress", note)  # noqa: E731
    r.commit("feat: start (#1)", {"docs/roadmap.md": doc("the game starts. It stops at a missing service.")})
    # A new sentence that shares a few words with the one it replaces ("It", "stops at", "service.") is new whole.
    r.commit(
        "feat: open the display (#2)",
        {"docs/roadmap.md": doc("the game starts. It opens the display, and then it stops at the camera service.")},
    )
    # In an edited sentence only the words that changed are new.
    r.commit(
        "feat: draw (#3)",
        {
            "docs/roadmap.md": doc(
                "it draws.\n\nThe game starts. It opens the display and the window, and then it stops at the "
                "camera service.\n\nIt draws a frame."
            )
        },
    )
    progress = site.history(r.root)["progress"]

    def marks(p):
        return [[(run["text"], run["new"]) for run in paragraph] for paragraph in p["paragraphs"]]

    # The first note of a milestone has nothing to compare with, so none of it is marked.
    assert marks(progress[0]) == [[("The game starts. It stops at a missing service.", False)]]
    assert marks(progress[1]) == [
        [("The game starts.", False), ("It opens the display, and then it stops at the camera service.", True)]
    ]
    assert marks(progress[2]) == [
        [("It draws.", True)],
        [
            ("The game starts. It opens the", False),
            ("display and the window,", True),
            ("and then it stops at the camera service.", False),
        ],
        [("It draws a frame.", True)],
    ]


@pytest.mark.parametrize(
    ("before", "note", "expected"),
    [
        # A single old word between two changes is part of one change.
        (
            "It starts the engine and stops.",
            "It starts its engine, the GPU and stops.",
            [[("It starts", False), ("its engine, the GPU", True), ("and stops.", False)]],
        ),
        # Another paragraph's sentence, and a change of case or spacing, are not new.
        ("It starts.\n\nIt stops.", "It  STOPS. It starts.", [[("It STOPS. It starts.", False)]]),
        (None, "It starts.", [[("It starts.", False)]]),
        # Each removed sentence is the edit of one new sentence at most: the one most like it.
        (
            "The game renders the loading screen and displays the menu.",
            "The game renders the updated loading screen and displays the menu. The game renders the menu.",
            [
                [
                    ("The game renders the", False),
                    ("updated", True),
                    ("loading screen and displays the menu.", False),
                    ("The game renders the menu.", True),
                ]
            ],
        ),
        # A word whose punctuation changed is new, though the sentences are paired without it.
        (
            "It runs for .5 seconds.",
            "It runs for 5 seconds.",
            [[("It runs for", False), ("5", True), ("seconds.", False)]],
        ),
        # A sentence that grows keeps its old words unmarked.
        (
            "The game starts its engine.",
            "The game starts its engine, opens the GPU driver, the display and the audio service, and creates a "
            "window and its images.",
            [
                [
                    ("The game starts its", False),
                    (
                        "engine, opens the GPU driver, the display and the audio service, and creates a window and "
                        "its images.",
                        True,
                    ),
                ]
            ],
        ),
        # A new sentence like one the note keeps is not an edit of it.
        (
            "The GPU clears the target.",
            "The GPU clears the target. The GPU draws the scene.",
            [[("The GPU clears the target.", False), ("The GPU draws the scene.", True)]],
        ),
    ],
)
def test_marked(before, note, expected):
    assert [[(run["text"], run["new"]) for run in p] for p in site.marked(before, note)] == expected


@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        ("It opens a channel (/dev/gpu). siicl answers.", ["It opens a channel (/dev/gpu).", "siicl answers."]),
        ('It asks "why?" It stops!  It ends.', ['It asks "why?"', "It stops!", "It ends."]),
        ("See boot.md for more. It ends.", ["See boot.md for more.", "It ends."]),
        ("One sentence", ["One sentence"]),
    ],
)
def test_sentences(paragraph, expected):
    assert site.sentences(paragraph) == expected


def test_history_does_not_depend_on_color_settings(repo):
    repo.git("config", "color.ui", "always")
    repo.git("config", "color.grep", "always")
    commits = site.history(repo.root)["commits"]
    assert [c["tests"] for c in commits] == [2, 2, 5, 6, 4, 4]


def test_history_refuses_a_shallow_clone(repo, tmp_path):
    clone = tmp_path / "clone"
    repo.git("clone", "-q", "--depth", "1", f"file://{repo.root}", str(clone))
    with pytest.raises(site.SiteError, match=r"shallow clone.*git fetch --unshallow.*fetch-depth: 0"):
        site.history(clone)


def test_history_removes_a_stage_that_is_gone(repo):
    repo.commit(
        "docs(roadmap): drop the window (#6)",
        {"docs/roadmap.md": roadmap_doc("Done", "Done", "Done", "the game starts and stops at its first call.")},
    )
    last = site.history(repo.root)["events"][-1]
    assert (last["kind"], last["milestone"], last["name"]) == ("removed", 1, "Window")


def test_two_stages_of_one_name_stay_two(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit("docs: plan (#1)", {"docs/roadmap.md": milestones_doc((None, [("Tests", "Done"), ("Tests", "Planned")]))})
    # A stage of another name inserted before them doesn't make them look new.
    r.commit(
        "docs: insert (#2)",
        {"docs/roadmap.md": milestones_doc((None, [("Setup", "Done"), ("Tests", "Done"), ("Tests", "Planned")]))},
    )
    r.commit(
        "feat: finish (#3)",
        {"docs/roadmap.md": milestones_doc((None, [("Setup", "Done"), ("Tests", "Done"), ("Tests", "Done")]))},
    )
    past = site.history(r.root)
    assert [(c["done"], c["total"]) for c in past["commits"]] == [(1, 2), (2, 3), (3, 3)]
    shas = [c["sha"] for c in past["commits"]]
    assert [
        (shas.index(e["sha"]), e["kind"], e["stage"], e["name"], e.get("from"), e["status"]) for e in past["events"]
    ] == [
        (0, "added", 1, "Tests", None, "Done"),
        (0, "added", 2, "Tests", None, "Planned"),
        (1, "added", 1, "Setup", None, "Done"),
        (2, "status", 3, "Tests", "Planned", "Done"),
    ]


def test_deleting_and_restoring_the_roadmap_are_roadmap_commits(repo):
    doc = (repo.root / "docs" / "roadmap.md").read_text(encoding="utf-8")
    repo.commit("chore: drop the roadmap (#6)", {"docs/roadmap.md": None})
    repo.commit("revert: restore the roadmap (#7)", {"docs/roadmap.md": doc})
    past = site.history(repo.root)
    commits = past["commits"]
    assert [c["roadmap"] for c in commits] == [False, True, True, True, True, True, True, True]
    assert [(c["done"], c["total"]) for c in commits[-2:]] == [(None, None), (3, 4)]
    # The stages are compared with the last roadmap that could be read, so neither commit changed them.
    assert not [e for e in past["events"] if e["sha"] in {commits[-2]["sha"], commits[-1]["sha"]}]
    assert [p["pr"] for p in past["progress"]] == [3]


def test_progress_waits_for_the_current_milestone_to_have_its_own_note(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit(
        "docs: plan (#1)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it starts.", [("B", "In progress")]), (None, [("C", "Planned")])
            )
        },
    )
    r.commit(
        "feat: run (#2)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]),
                ("it starts.", [("B", "Done")]),
                ("it runs.", [("C", "In progress")]),
                (None, [("D", "Planned")]),
            )
        },
    )
    # Milestone 3 is current and has no progress note yet: the notes of milestones 1 and 2 are no advance.
    r.commit(
        "feat: draw (#3)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]),
                ("it starts.", [("B", "Done")]),
                ("it runs.", [("C", "Done")]),
                (None, [("D", "In progress")]),
            )
        },
    )
    data = site.build(r.root, tmp_path / "site", REPO, env={})
    assert [(p["pr"], p["milestone"], p["text"]) for p in data["progress"]] == [
        (1, 1, "It starts."),
        (2, 2, "It runs."),
    ]
    assert data["current"] == 3
    assert data["milestones"][3]["progress"] is None
    # The hero shows the newest entry when the current milestone has no note.
    assert data["progress"][-1]["text"] == "It runs."


def test_finishing_a_milestone_keeps_the_advance_of_its_note(tmp_path):
    r = Repo(tmp_path / "repo")
    r.commit(
        "docs: plan (#1)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it starts.", [("B", "In progress")]), (None, [("C", "Planned")])
            )
        },
    )
    # One commit finishes milestone 1 and changes its note; milestone 2, now current, has no note yet.
    r.commit(
        "feat: run (#2)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it runs.", [("B", "Done")]), (None, [("C", "Planned")])
            )
        },
    )
    # A later commit that leaves that note as it was doesn't replay it.
    r.commit(
        "feat: draw (#3)",
        {
            "docs/roadmap.md": milestones_doc(
                (None, [("A", "Done")]), ("it runs.", [("B", "Done")]), (None, [("C", "In progress")])
            )
        },
    )
    data = site.build(r.root, tmp_path / "site", REPO, env={})
    assert [(p["pr"], p["milestone"], p["text"]) for p in data["progress"]] == [
        (1, 1, "It starts."),
        (2, 1, "It runs."),
    ]
    assert data["current"] == 2
    assert data["milestones"][2]["progress"] is None
    # The hero shows the newest entry when the current milestone has no note.
    assert data["progress"][-1]["text"] == "It runs."


def test_the_data_names_the_branch_whose_history_it_walked(repo, tmp_path):
    head = repo.git("rev-parse", "HEAD").strip()
    assert site.walked_ref(repo.root, env={}) == "main"
    repo.git("checkout", "-q", "-b", "feat/x")
    assert site.build(repo.root, tmp_path / "site", REPO, env={})["built"]["ref"] == "feat/x"
    repo.git("checkout", "-q", "--detach")
    short = repo.git("rev-parse", "--short", "HEAD").strip()
    assert site.walked_ref(repo.root, env={}) == short
    # GitHub Actions names the ref it checked out at HEAD; a ref checked out at another commit is not this one.
    assert site.walked_ref(repo.root, env={"GITHUB_REF_NAME": "v1", "GITHUB_SHA": head}) == "v1"
    assert site.walked_ref(repo.root, env={"GITHUB_REF_NAME": "v1", "GITHUB_SHA": "0" * 40}) == short


@pytest.mark.parametrize(
    ("subject", "body", "expected"),
    [
        ("feat(boot): run games on dynarmic (#6)", "", (6, "feat(boot): run games on dynarmic")),
        ("Merge pull request #12 from owner/branch", "fix: a title\n\nmore", (12, "fix: a title")),
        ("Merge pull request #12 from owner/branch", "", (12, "owner/branch")),
        ("chore: no pull request", "", (None, "chore: no pull request")),
        ("docs: mention (#7) in the middle", "", (None, "docs: mention (#7) in the middle")),
    ],
)
def test_pull_request(subject, body, expected):
    assert site.pull_request(subject, body) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("feat(boot): run games on dynarmic", ("Feature", "boot", "Run games on dynarmic")),
        ("fix: lowercase paths", ("Fix", None, "Lowercase paths")),
        ("refactor(sass)!: keep operands", ("Refactor", "sass", "Keep operands")),
        ("test: cover it", ("Test", None, "Cover it")),
        ("wip: something", ("Change", None, "Something")),
        ("Update the readme", ("Change", None, "Update the readme")),
    ],
)
def test_describe(title, expected):
    assert site.describe(title) == expected


@pytest.mark.parametrize(
    ("remote", "url"),
    [
        ("https://github.com/0x00trace/siicl.git", "https://github.com/0x00trace/siicl"),
        ("https://github.com/0x00trace/siicl/", "https://github.com/0x00trace/siicl"),
        ("https://user:token@github.com/o/r.git", "https://github.com/o/r"),
        ("git@github.com:o/r.git", "https://github.com/o/r"),
        ("ssh://git@github.com/o/r.git", "https://github.com/o/r"),
        ("ssh://git@example.com:2222/group/sub/r.git", "https://example.com/group/sub/r"),
        ("git://example.com:9418/o/r.git", "https://example.com/o/r"),
        ("https://forge.example:8443/owner/siicl", "https://forge.example:8443/owner/siicl"),
        ("https://user@forge.example:8443/owner/siicl.git", "https://forge.example:8443/owner/siicl"),
        ("http://forge.example:8080/group/sub/r/", "http://forge.example:8080/group/sub/r"),
        ("/home/me/siicl", None),
        ("../siicl", None),
        ("file:///home/me/siicl", None),
        ("https://user:token@host/single", None),
        ("https://user:p@ss@forge.example/o/r.git", "https://forge.example/o/r"),
        ("u@ser@forge.example:o/r.git", "https://forge.example/o/r"),
        ("https://github.com/o/r?token=x#readme", "https://github.com/o/r"),
        ("git@github.com:o/r.git?token=x#frag", "https://github.com/o/r"),
        ("git@github.com:o/r#readme", "https://github.com/o/r"),
        ("git@github.com:?token=x", None),
        ("HTTPS://GitHub.com/o/r", "https://github.com/o/r"),
        ("https://[::1]:8443/o/r", "https://[::1]:8443/o/r"),
        ("https://host:port/o/r", None),
        ("ftp://host/o/r", None),
        ("https://host/o/../r", None),
        ("host:/srv/o/r", None),
        ("C:/Users/me/siicl", None),
    ],
)
def test_web_url(remote, url):
    assert site.web_url(remote) == url


def test_repo_url_refuses_an_address_without_owner_and_repository(repo):
    with pytest.raises(site.SiteError, match="owner and a repository") as err:
        site.repo_url(repo.root, "https://user:token@host/single", env={})
    assert "token" not in str(err.value)
    # A remote origin of that kind leaves the page without links, and without its password.
    repo.git("remote", "add", "origin", "https://user:token@host/single")
    assert site.repo_url(repo.root, None, env={}) is None


def test_repo_url_prefers_the_option_then_github_actions_then_origin(repo):
    actions = {"GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "x/y"}
    assert site.repo_url(repo.root, None, env={}) is None
    repo.git("remote", "add", "origin", "git@github.com:o/r.git")
    assert site.repo_url(repo.root, None, env={}) == "https://github.com/o/r"
    assert site.repo_url(repo.root, None, env=actions) == "https://github.com/x/y"
    assert site.repo_url(repo.root, "https://example.com/a/b/", env=actions) == "https://example.com/a/b"


def test_build_writes_the_page_with_its_data(repo, tmp_path):
    out = tmp_path / "site"
    data = site.build(repo.root, out, REPO)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "{{" not in page
    assert "<title>SIICL: The first frame</title>" in page
    assert (
        '<meta name="description" content="Progress of SIICL, a Switch 2 compatibility layer for Linux and Windows. '
        "Now on milestone 1: The first frame. The roadmap has 2 milestones, numbered from 0, and 3 of 4 stages are "
        'done.">'
    ) in page
    inlined = json.loads(DATA.search(page).group(1))
    assert inlined == data
    assert inlined["repo"] == REPO
    assert inlined["built"]["sha"] == repo.git("rev-parse", "HEAD").strip()
    assert inlined["built"]["ref"] == "main"
    assert inlined["current"] == 1
    assert [m["goal"] for m in inlined["milestones"]] == ["Read the files", "Show the first frame"]
    assert inlined["milestones"][1]["progress"] == "The game starts and stops at its first call."
    assert inlined["milestones"][0]["stages"][1] == {
        "number": 2,
        "name": "Scanner",
        "status": "Done",
        "work": "Scan the code",
        "done_when": "Tests scan it",
    }
    for asset in site.ASSETS.rglob("*"):
        if asset.is_file() and asset.name != "index.html":
            assert (out / asset.relative_to(site.ASSETS)).read_bytes() == asset.read_bytes()


def test_inlined_data_cannot_close_its_script_element(repo, tmp_path):
    work = "Read </script><script>alert(1)</script> & more"
    repo.commit(
        "docs(roadmap): an awkward cell (#6)", {"docs/roadmap.md": roadmap_doc("Done", "Done", "Done", "x.", work=work)}
    )
    site.build(repo.root, tmp_path / "site", REPO)
    raw = DATA.search((tmp_path / "site" / "index.html").read_text(encoding="utf-8")).group(1)
    assert "<" not in raw and ">" not in raw and "&" not in raw
    assert json.loads(raw)["milestones"][0]["stages"][0]["work"] == work


def test_assets_make_no_request_to_another_host():
    checked = 0
    for asset in site.ASSETS.rglob("*"):
        if asset.suffix in {".html", ".css", ".js", ".svg"}:
            text = asset.read_text(encoding="utf-8")
            assert set(URL.findall(text)) <= NAMESPACES, asset.name
            assert not re.search(r"""(?:src|href)=["']?//|url\(\s*["']?(?:https?:)?//|@import""", text), asset.name
            checked += 1
    assert checked == 4


def test_built_page_links_only_into_the_repository(repo, tmp_path):
    site.build(repo.root, tmp_path / "site", REPO)
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert {u for u in URL.findall(page) if not u.startswith(REPO + "/") and u != REPO} <= NAMESPACES


def test_cli_builds_the_site(repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "project_root", lambda: repo.root)
    out = tmp_path / "out"
    assert cli.main(["site", "--out", str(out), "--repo-url", REPO]) == 0
    assert "6 commits" in capsys.readouterr().out
    assert (out / "index.html").is_file() and (out / "fonts" / "rubik-latin.woff2").is_file()


def test_cli_reports_a_folder_that_is_not_a_repository(tmp_path, monkeypatch, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "roadmap.md").write_text(
        roadmap_doc("Done", "Done", "Planned", "it starts."), encoding="utf-8"
    )
    monkeypatch.setattr(paths, "project_root", lambda: tmp_path)
    assert cli.main(["site", "--out", str(tmp_path / "out")]) == 1
    assert "git log failed" in capsys.readouterr().err


def test_the_current_roadmap_must_be_readable(repo, tmp_path):
    (repo.root / "docs" / "roadmap.md").write_text(roadmap_doc("Done", "Done", "Started", "x."), encoding="utf-8")
    with pytest.raises(roadmap.RoadmapError, match="unknown status"):
        site.build(repo.root, tmp_path / "site", REPO)
