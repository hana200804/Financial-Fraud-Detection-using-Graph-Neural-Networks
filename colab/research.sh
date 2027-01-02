#!/usr/bin/env bash
# Research phase on Colab, one question per stage. Protocol: docs/tasks/research/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs reports
stage="${1:?usage: colab/research.sh r1|r2|r3|r4|r5|format|final|final_gnn|new_attempts|none|none_gnn|none_final}"
export PYTHONUNBUFFERED=1

git diff --quiet HEAD -- configs/research.yaml configs/none.yaml configs/none_gnn.yaml || {
    echo "ERROR: research.yaml, none.yaml or none_gnn.yaml in configs differs from git HEAD" >&2
    exit 1
}
git log -1 --format='research.yaml locked in %h at %cI' -- configs/research.yaml | tee "logs/research_${stage}_locked.txt"
git log -1 --format='none_gnn.yaml locked in %h at %cI' -- configs/none_gnn.yaml | tee -a "logs/research_${stage}_locked.txt"
git log -1 --format='running %h' | tee -a "logs/research_${stage}_locked.txt"

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/research_environment.txt

if [ "$stage" != none_final ] && [ ! -f data/processed/ibm_replay/day_end.parquet ]; then
    echo "== Replay HI-Small"
    python scripts/replay_prepare.py | tee logs/research_prepare.txt
fi

# Scores from an earlier stage on this machine are reused.
train() {
    for view in "$@"; do
        [ -f "data/predictions/research/$view.parquet" ] ||
            python scripts/research_train.py --views "$view" | tee "logs/research_${stage}_train_$view.txt"
    done
}

echo "== Run $stage"
case "$stage" in
r1)
    train tx minute day_end
    python scripts/research_evaluate.py r1 | tee logs/research_r1_evaluate.txt
    ;;
r2)
    train minute
    python scripts/research_policies.py | tee logs/research_r2_evaluate.txt
    ;;
r3)
    train minute none
    python scripts/research_blindspot.py | tee logs/research_r3_evaluate.txt
    ;;
r4)
    train minute
    python scripts/research_gnn.py | tee -a logs/research_r4_train.txt
    python scripts/research_evaluate.py r4 | tee logs/research_r4_evaluate.txt
    ;;
r5)
    train minute delay_1 delay_3
    for mode in frozen full reviewed reviewed_random; do
        [ -f "data/predictions/research/$mode.parquet" ] ||
            python scripts/research_feedback.py --modes "$mode" | tee "logs/research_r5_train_$mode.txt"
    done
    python scripts/research_evaluate.py r5 | tee logs/research_r5_evaluate.txt
    ;;
final)
    python scripts/research_final.py | tee logs/research_final.txt
    ;;
final_gnn)
    python scripts/research_final.py --gnn | tee -a logs/research_final_gnn.txt
    ;;
new_attempts)
    python scripts/research_new_attempts.py | tee logs/research_new_attempts.txt
    ;;
none)
    # Protocol: docs/tasks/none/README.md
    [ -f data/processed/ibm_replay/owner.parquet ] ||
        python scripts/none_prepare.py | tee logs/research_none_prepare.txt
    train $(python -c 'import yaml; print(*yaml.safe_load(open("configs/none.yaml"))["runs"])')
    for part in anatomy evaluate ceiling; do
        python "scripts/none_$part.py" | tee "logs/research_none_$part.txt"
    done
    ;;
none_gnn)
    # Needs a GPU. Protocol: N7 in docs/tasks/none/README.md
    [ -f data/processed/ibm_replay/owner.parquet ] ||
        python scripts/none_prepare.py | tee logs/research_none_prepare.txt
    train none none_both
    for run in none_gnn none_gnn_both; do
        [ -f "data/predictions/research/$run.parquet" ] ||
            python scripts/none_gnn.py --run "$run" | tee -a "logs/research_none_gnn_$run.txt"
    done
    python scripts/none_gnn_evaluate.py | tee logs/research_none_gnn_evaluate.txt
    ;;
none_final)
    python scripts/none_final.py | tee -a logs/research_none_final.txt
    ;;
format)
    train minute minute_noformat
    python scripts/research_evaluate.py format | tee logs/research_format_evaluate.txt
    ;;
*)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac

rm -f "research_$stage.zip"
results=(reports/research_"${stage%_gnn}"*)
[[ "$stage" != none* ]] || results=(reports/"$stage"_*)
zip -qr "research_$stage.zip" "${results[@]}" logs/research_*
echo "== DONE $stage"
