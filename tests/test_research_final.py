import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts import research_final

FINAL = {
    "ibm": {"dataset": "LI-Small", "expected": None},
    "research": {"policies": {"names": ["cap"], "per_group": [2]}, "queue": {"primary_k": 50}},
    "views": ["minute", "none"],
    "modes": ["full"],
    "evaluate": ["r1"],
}


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for folder in ("configs", "reports", "scripts", "src"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "keep.txt").write_text("", encoding="utf-8")
    values = {
        "ibm": {"raw_dir": "data/raw/ibm", "expected": {"kept": 5}, "window_days": 3},
        "research": {"policies": {"score": "minute", "per_group": [1, 2]}, "queue": {"k": [50, 100], "primary_k": 100}},
        "evaluation": {"seeds": [42]},
        "research_final": FINAL,
    }
    for name, value in values.items():
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True, capture_output=True)

    git("init", "-q")
    steps = []

    def record(name, output=None):
        def run(argv=None, root=None):
            steps.append((name, *(argv or [])))
            if output:
                pd.DataFrame({"x": [1]}).to_csv(root / f"reports/{output}", index=False)
        return run

    monkeypatch.setattr(research_final.replay_prepare, "prepare", record("prepare"))
    monkeypatch.setattr(research_final.research_train, "main", record("train"))
    monkeypatch.setattr(research_final.research_feedback, "main", record("feedback"))
    monkeypatch.setattr(research_final.research_evaluate, "main", record("evaluate", "research_r1_runs.csv"))
    monkeypatch.setattr(research_final.research_policies, "main", record("policies", "research_r2_policies.csv"))
    monkeypatch.setattr(research_final.research_blindspot, "main", record("blindspot"))
    monkeypatch.setitem(sys.modules, "research_gnn", SimpleNamespace(main=record("gnn", "research_r4_runs.csv")))
    return tmp_path, git, steps


def test_the_dataset_stays_sealed_until_everything_is_committed(repository):
    root, git, steps = repository
    git("add", "configs/ibm.yaml", "src", "scripts")
    git("commit", "-q", "-m", "code only")
    with pytest.raises(SystemExit, match="must be committed"):
        research_final.main([], root=root)
    git("add", "-A")
    git("commit", "-q", "-m", "lock")
    (root / "configs/research_final.yaml").write_text("changed: true", encoding="utf-8")
    with pytest.raises(SystemExit, match="must be committed"):
        research_final.main([], root=root)
    assert steps == []


def test_the_locked_procedure_runs_once_in_its_own_workspace(repository):
    root, git, steps = repository
    git("add", "-A")
    git("commit", "-q", "-m", "lock")
    research_final.main([], root=root)
    assert steps == [
        ("prepare",), ("train", "--views", "minute"), ("train", "--views", "none"), ("feedback", "--modes", "full"),
        ("evaluate", "r1"), ("policies",), ("blindspot",),
    ]
    workspace = root / "data/processed/final/configs"
    ibm = yaml.safe_load((workspace / "ibm.yaml").read_text(encoding="utf-8"))
    assert ibm == {"raw_dir": "data/raw/ibm", "expected": None, "window_days": 3, "dataset": "LI-Small"}
    research = yaml.safe_load((workspace / "research.yaml").read_text(encoding="utf-8"))
    assert research["policies"] == {"score": "minute", "names": ["cap"], "per_group": [2]}
    assert research["queue"] == {"k": [50, 100], "primary_k": 50}
    assert sorted(path.name for path in (root / "reports").glob("*.csv")) == [
        "research_final_r1_runs.csv", "research_final_r2_policies.csv",
    ]

    # The GNN part continues in the same workspace, with the settings the pilot chose on HI-Small.
    (root / "reports/research_r4_pilot.csv").write_text("hidden\n64\n", encoding="utf-8")
    steps.clear()
    research_final.main(["--gnn"], root=root)
    assert steps == [("gnn",), ("evaluate", "r4")]
    names = [path.name for path in (root / "reports").glob("research_final_*.csv")]
    assert "research_final_r4_runs.csv" in names and not any("pilot" in name for name in names)

    config = root / "configs/research_final.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
    git("commit", "-aqm", "another lock")
    with pytest.raises(SystemExit, match="another configuration"):
        research_final.main([], root=root)
    shutil.rmtree(root / "data")  # A new machine that has the committed results
    with pytest.raises(SystemExit, match="only once"):
        research_final.main([], root=root)


def test_an_interrupted_run_stops_when_any_other_configuration_file_changed(repository):
    root, git, steps = repository
    git("add", "-A")
    git("commit", "-q", "-m", "lock")
    research_final.main([], root=root)
    steps.clear()
    (root / "scripts/keep.txt").write_text("a technical fix", encoding="utf-8")
    git("commit", "-aqm", "fix the code")
    research_final.main([], root=root)  # The protocol allows technical fixes
    assert steps

    steps.clear()
    (root / "configs/evaluation.yaml").write_text("seeds: [99]", encoding="utf-8")
    git("commit", "-aqm", "other seeds")
    with pytest.raises(SystemExit, match="another configuration"):
        research_final.main([], root=root)
    assert steps == []
    seeds = (root / "data/processed/final/configs/evaluation.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(seeds) == {"seeds": [42]}
