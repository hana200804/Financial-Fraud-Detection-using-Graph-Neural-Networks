"""Run the locked procedure once on the sealed dataset, in a workspace of its own."""

import argparse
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
WORKSPACE = "data/processed/final"


def require_locked(root: Path, config: str = CONFIG) -> str:
    """The dataset stays sealed until the final configuration is part of the git history."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    commit = git("log", "-1", "--format=%h at %cI", "--", config).stdout.strip()
    if not commit or git("status", "--porcelain", "--", "configs", "scripts", "src").stdout.strip():
        raise SystemExit(f"{config} and the code must be committed before the sealed dataset is opened")
    # A run also reads the other files in configs, so a change in any of them is another configuration.
    return f"{commit}, configs {git('rev-parse', 'HEAD:configs').stdout.strip()}"


def build_workspace(root: Path, final: dict, workspace: Path) -> Path:
    (workspace / "configs").mkdir(parents=True, exist_ok=True)
    (workspace / "reports").mkdir(exist_ok=True)
    shutil.copy(root / "configs/evaluation.yaml", workspace / "configs")
    for name in [name for name in ("ibm", "research", "none") if name in final]:
        config = yaml.safe_load((root / f"configs/{name}.yaml").read_text(encoding="utf-8"))
        for section, value in final[name].items():
            # Lists and numbers replace the old ones. Everything not named stays as locked before.
            merged = isinstance(value, dict) and isinstance(config.get(section), dict)
            config[section] = {**config[section], **value} if merged else value
        text = yaml.safe_dump(config, sort_keys=False)
        (workspace / f"configs/{name}.yaml").write_text(text, encoding="utf-8")
    return workspace


def open_once(root: Path, config: str, directory: str, published: str) -> tuple[dict, Path]:
    """Check the lock and return the final configuration with the workspace of the sealed dataset."""
    lock = require_locked(root, config)
    opened = root / directory / "locked.txt"
    # An interrupted run may continue, but only under the configuration it started with.
    if opened.exists() and opened.read_text(encoding="utf-8") != lock:
        raise SystemExit("The sealed dataset was opened under another configuration")
    if not opened.exists() and list((root / "reports").glob(published)):
        raise SystemExit(
            "The sealed dataset was already scored. It is opened only once. "
            f"To check the published numbers, delete reports/{published} in your own copy first."
        )
    print(f"{config} locked in {lock}", flush=True)
    final = yaml.safe_load((root / config).read_text(encoding="utf-8"))
    workspace = build_workspace(root, final, root / directory)
    opened.write_text(lock, encoding="utf-8")
    return final, workspace


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gnn", action="store_true", help="The slow GNN comparison, after the run without this flag")
    args = parser.parse_args(argv)
    final, workspace = open_once(root, CONFIG, WORKSPACE, "research_final_*.csv")

    if args.gnn:
        import research_gnn

        # The pilot on HI-Small already chose the settings, so nothing is tuned here.
        shutil.copy(root / "reports/research_r4_pilot.csv", workspace / "reports")
        research_gnn.main([], root=workspace)
        research_evaluate.main(["r4"], root=workspace)
    else:
        if not (workspace / "data/processed/ibm_replay/minute.parquet").exists():
            replay_prepare.prepare(root=workspace)
        for script, flag, runs in (
            (research_train, "--views", final["views"]), (research_feedback, "--modes", final["modes"]),
        ):
            for run in runs:
                if not (workspace / f"data/predictions/research/{run}.parquet").exists():
                    script.main([flag, run], root=workspace)
        for question in final["evaluate"]:
            print(f"\n== {question}", flush=True)
            research_evaluate.main([question], root=workspace)
        print("\n== r2", flush=True)
        research_policies.main([], root=workspace)
        print("\n== r3", flush=True)
        research_blindspot.main([], root=workspace)
    for path in sorted((workspace / "reports").glob("research_*.csv")):
        if "pilot" not in path.name:
            shutil.copy(path, root / "reports" / path.name.replace("research_", "research_final_", 1))


if __name__ == "__main__":
    main()
