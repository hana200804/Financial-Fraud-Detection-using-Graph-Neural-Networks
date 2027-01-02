"""Run one locked N7 event GNN experiment for laundering outside described attempts."""

import argparse
from pathlib import Path

import torch
import yaml

if __package__:
    from . import research_gnn
else:
    import research_gnn

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=["none_gnn", "none_gnn_both"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("N7 needs a CUDA GPU. Use --device cpu for small CPU runs.")

    configs = root / "configs"
    research = yaml.safe_load((configs / "research.yaml").read_text(encoding="utf-8"))
    none = yaml.safe_load((configs / "none_gnn.yaml").read_text(encoding="utf-8"))
    seeds = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))["seeds"]
    research["gnn"] = research["gnn"] | {"pilot": none["pilot"]}
    run = none["runs"][args.run]
    research_gnn.run_experiment(
        root, research, seeds, torch.device(args.device), run["memory"],
        run=args.run, blocks=run["blocks"], only_none=True,
    )


if __name__ == "__main__":
    main()
