"""Run the locked procedure once on the sealed dataset, in a workspace of its own."""

import shutil
import subprocess
from pathlib import Path

import yaml

if __package__:
    from . import (
        replay_prepare, research_blindspot, research_evaluate, research_feedback, research_policies, research_train,
    )
else:
    import replay_prepare
    import research_blindspot
    import research_evaluate
    import research_feedback
    import research_policies
    import research_train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/research_final.yaml"


def require_locked(root: Path) -> str:
    """The dataset stays sealed until the final configuration is part of the git history."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    commit = git("log", "-1", "--format=%h at %cI", "--", CONFIG).stdout.strip()
    if not commit or git("diff", "--quiet", "HEAD", "--", "configs", "scripts", "src").returncode:
        raise SystemExit(f"{CONFIG} and the code must be committed before the sealed dataset is opened")
    return commit


def build_workspace(root: Path, final: dict) -> Path:
    workspace = root / "data/processed/final"
    (workspace / "configs").mkdir(parents=True, exist_ok=True)
    (workspace / "reports").mkdir(exist_ok=True)
    shutil.copy(root / "configs/evaluation.yaml", workspace / "configs")
    for name in ("ibm", "research"):
        config = yaml.safe_load((root / f"configs/{name}.yaml").read_text(encoding="utf-8"))
        for section, value in final[name].items():
            # Lists and numbers replace the old ones. Everything not named stays as locked before.
            merged = isinstance(value, dict) and isinstance(config.get(section), dict)
            config[section] = {**config[section], **value} if merged else value
        text = yaml.safe_dump(config, sort_keys=False)
        (workspace / f"configs/{name}.yaml").write_text(text, encoding="utf-8")
    return workspace


def main(root: Path = ROOT) -> None:
    if list((root / "reports").glob("research_final_*.csv")):
        raise SystemExit("The sealed dataset was already scored. It is opened only once.")
    print(f"{CONFIG} locked in {require_locked(root)}", flush=True)
    final = yaml.safe_load((root / CONFIG).read_text(encoding="utf-8"))
    workspace = build_workspace(root, final)

    if not (workspace / "data/processed/ibm_replay/minute.parquet").exists():
        replay_prepare.prepare(root=workspace)
    for script, flag, runs in ((research_train, "--views", final["views"]), (research_feedback, "--modes", final["modes"])):
        for run in runs:
            if not (workspace / f"data/predictions/research/{run}.parquet").exists():
                script.main([flag, run], root=workspace)
    if "gnn" in final["steps"]:
        import research_gnn

        # The pilot on HI-Small already chose the settings, so nothing is tuned here.
        shutil.copy(root / "reports/research_r4_pilot.csv", workspace / "reports")
        research_gnn.main([], root=workspace)
    for question in final["evaluate"]:
        print(f"\n== {question}", flush=True)
        research_evaluate.main([question], root=workspace)
    if "policies" in final["steps"]:
        print("\n== r2", flush=True)
        research_policies.main([], root=workspace)
    if "blindspot" in final["steps"]:
        print("\n== r3", flush=True)
        research_blindspot.main([], root=workspace)
    for path in sorted((workspace / "reports").glob("research_*.csv")):
        if "pilot" not in path.name:
            shutil.copy(path, root / "reports" / path.name.replace("research_", "research_final_", 1))


if __name__ == "__main__":
    main()
