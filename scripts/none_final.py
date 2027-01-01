"""Run the locked NONE study once on the second sealed dataset, in a workspace of its own (N6)."""

import shutil
from pathlib import Path

if __package__:
    from . import (
        none_anatomy, none_ceiling, none_evaluate, none_prepare, replay_prepare, research_policies, research_train,
    )
    from .research_final import open_once
else:
    import none_anatomy
    import none_ceiling
    import none_evaluate
    import none_prepare
    import replay_prepare
    import research_policies
    import research_train
    from research_final import open_once

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "data/processed/none_final"


def score(final: dict, workspace: Path) -> None:
    data = workspace / "data/processed/ibm_replay"
    if not all((data / f"{name}.parquet").exists() for name in ("transactions", "tx", "minute")):
        replay_prepare.prepare(root=workspace)
    if not all((data / f"{name}.parquet").exists() for name in ("extra", "lifetime", "owner")):
        none_prepare.prepare(root=workspace)
    print("\n== anatomy", flush=True)
    none_anatomy.main(root=workspace)
    for run in final["none"]["runs"]:
        if not (workspace / f"data/predictions/research/{run}.parquet").exists():
            research_train.main(["--views", run], root=workspace)
    for name, script in (("evaluate", none_evaluate), ("ceiling", none_ceiling)):
        print(f"\n== {name}", flush=True)
        script.main(root=workspace)
    print("\n== cap", flush=True)
    research_policies.main([], root=workspace)


def main(root: Path = ROOT) -> None:
    # Exists only between the end of scoring and the last copied table, so an interrupted copy can be finished.
    publishing = root / WORKSPACE / "publishing.txt"
    if list((root / "reports").glob("none_final_*.csv")) and not publishing.exists():
        raise SystemExit("HI-Medium was already scored. It is opened only once.")
    final, workspace = open_once(root, "configs/none_final.yaml", WORKSPACE, "none_final_*.csv")
    if not publishing.exists():
        score(final, workspace)
        publishing.touch()
    for path in sorted((workspace / "reports").glob("*.csv")):
        name = path.name.replace("research_r2_", "cap_").removeprefix("none_")
        shutil.copy(path, root / "reports" / f"none_final_{name}")
    publishing.unlink()


if __name__ == "__main__":
    main()
