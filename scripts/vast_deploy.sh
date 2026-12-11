#!/usr/bin/env bash
# Wipe workspace checkout, sync code, fetch upstream benchmarks, setup, start RQ1 verifier scoring.
set -euo pipefail
WORK="${WORKSPACE:-/workspace}"
REPO="$WORK/FactCheck"
BRANCH="${FACTCHECK_BRANCH:-thesis/m0-m6-benchmarks}"
ARCHIVE="${1:-}"

rm -rf "$REPO"
mkdir -p "$WORK"

if [[ -n "$ARCHIVE" ]]; then
  mkdir -p "$REPO"
  tar -xzf "$ARCHIVE" -C "$REPO" --strip-components=1 2>/dev/null || tar -xzf "$ARCHIVE" -C "$REPO"
else
  git clone --branch "$BRANCH" --depth 1 "https://github.com/Maximus01122/FactCheck.git" "$REPO"
fi

cd "$REPO"
chmod +x scripts/vast_setup.sh scripts/vast_rq1_verifier_runs.sh

mkdir -p data/upstream
clone_if_missing() {
  local dir="$1" url="$2"
  if [[ ! -d "data/upstream/$dir/.git" ]]; then
    git clone --depth 1 "$url" "data/upstream/$dir"
  fi
}
clone_if_missing wice "https://github.com/ryokamoi/wice.git"
clone_if_missing RAGTruth "https://github.com/ParticleMedia/RAGTruth.git"
clone_if_missing scifact "https://github.com/allenai/scifact.git"
clone_if_missing HaluEval "https://github.com/RUCAIBox/HaluEval.git"

if [[ ! -f data/upstream/scifact/data/corpus.jsonl ]]; then
  echo "Downloading SciFact data release..."
  curl -fsSL "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz" -o /tmp/scifact-data.tar.gz
  tar -xzf /tmp/scifact-data.tar.gz -C data/upstream/scifact
fi

bash scripts/vast_setup.sh 2>&1 | tee artifacts/cluster/vast_setup.log
nohup bash scripts/vast_rq1_verifier_runs.sh >> artifacts/vast_rq1_logs/nohup.log 2>&1 &
echo "deploy started; scorer pid $! ; tail -f artifacts/vast_rq1_logs/master.log"