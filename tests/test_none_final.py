import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts import none_final


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for folder in ("configs", "reports", "scripts", "src"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "keep.txt").write_text("", encoding="utf-8")
    values = {
        "ibm": {"raw_dir": "data/raw/ibm", "expected": {"kept": 5}},
        "research": {"policies": {"names": ["cap", "component"]}, "queue": {"k": [20, 100]}},
        "evaluation": {"seeds": [42]},
        "none": {"big_payer": 1000, "runs": ["none", "none_both", "minute"]},
        "none_final": {
            "ibm": {"dataset": "HI-Medium", "expected": None},
            "research": {"policies": {"names": ["cap"]}},
            "none": {"runs": ["none", "none_both"]},
        },
    }
    for name, value in values.items():
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True, capture_output=True)

    git("init", "-q")
    steps = []

    def record(name, *outputs):
        def run(argv=None, root=None):
            steps.append((name, *(argv or [])))
            for output in outputs:
                path = root / output
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"x": [1]}).to_csv(path, index=False)
        return run

    data = "data/processed/ibm_replay"
    monkeypatch.setattr(none_final, "replay_prepare", SimpleNamespace(prepare=record("prepare", f"{data}/minute.parquet")))
    monkeypatch.setattr(none_final, "none_prepare", SimpleNamespace(prepare=record("blocks", f"{data}/owner.parquet")))
    monkeypatch.setattr(none_final, "research_train", SimpleNamespace(main=record("train")))
    for name, output in (("anatomy", "none_kinds"), ("evaluate", "none_runs"), ("ceiling", "none_ceiling")):
        monkeypatch.setattr(none_final, f"none_{name}", SimpleNamespace(main=record(name, f"reports/{output}.csv")))
    monkeypatch.setattr(none_final, "research_policies", SimpleNamespace(main=record("cap", "reports/research_r2_policies.csv")))
    return tmp_path, git, steps


def test_hi_medium_stays_sealed_until_the_configuration_is_committed(repository):
    root, git, steps = repository
    git("add", "configs/none.yaml", "src", "scripts")
    git("commit", "-q", "-m", "code only")
    with pytest.raises(SystemExit, match="none_final.yaml and the code must be committed"):
        none_final.main(root=root)
    assert steps == []


def test_hi_medium_is_scored_once_with_the_locked_settings(repository):
    root, git, steps = repository
    git("add", "-A")
    git("commit", "-q", "-m", "lock")
    none_final.main(root=root)
    assert steps == [
        ("prepare",), ("blocks",), ("anatomy",), ("train", "--views", "none"), ("train", "--views", "none_both"),
        ("evaluate",), ("ceiling",), ("cap",),
    ]
    workspace = root / "data/processed/none_final/configs"
    read = lambda name: yaml.safe_load((workspace / f"{name}.yaml").read_text(encoding="utf-8"))
    assert read("ibm") == {"raw_dir": "data/raw/ibm", "expected": None, "dataset": "HI-Medium"}
    assert read("none") == {"big_payer": 1000, "runs": ["none", "none_both"]}
    assert read("research")["policies"] == {"names": ["cap"]}
    assert sorted(path.name for path in (root / "reports").glob("*.csv")) == [
        "none_final_cap_policies.csv", "none_final_ceiling.csv", "none_final_kinds.csv", "none_final_runs.csv",
    ]

    # An interrupted run continues without preparing the data again.
    steps.clear()
    none_final.main(root=root)
    assert ("prepare",) not in steps and ("blocks",) not in steps

    (root / "data/processed/none_final/locked.txt").unlink()  # A new machine that has the committed results
    with pytest.raises(SystemExit, match="only once"):
        none_final.main(root=root)
