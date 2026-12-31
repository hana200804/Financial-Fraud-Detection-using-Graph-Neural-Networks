#!/usr/bin/env bash
# Research phase on Colab, one question per stage. Protocol: docs/tasks/research/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs reports
stage="${1:?usage: colab/research.sh r1}"
export PYTHONUNBUFFERED=1

git diff --quiet HEAD -- configs/research.yaml || {
    echo "ERROR: configs/research.yaml differs from git HEAD" >&2
    exit 1
}
git log -1 --format='research.yaml locked in %h at %cI' -- configs/research.yaml | tee "logs/research_${stage}_locked.txt"

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/research_environment.txt

if [ ! -f data/processed/ibm_replay/day_end.parquet ]; then
    echo "== Replay HI-Small"
    python scripts/replay_prepare.py | tee logs/research_prepare.txt
fi

case "$stage" in
r1)
    echo "== Train"
    python scripts/research_train.py --views tx minute day_end | tee logs/research_r1_train.txt
    ;;
format)
    python scripts/research_train.py --views minute_noformat | tee logs/research_format_train.txt
    ;;
*)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac

echo "== Evaluate $stage"
python scripts/research_evaluate.py "$stage" | tee "logs/research_${stage}_evaluate.txt"

rm -f "research_$stage.zip"
zip -qr "research_$stage.zip" reports/research_"$stage"_* logs/research_*
echo "== DONE $stage"
