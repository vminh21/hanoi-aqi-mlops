#!/usr/bin/env bash
# Keep the pipeline's state (data, predictions, MLflow store) on the `state` branch,
# so scheduled GitHub Actions runs pick up where the last run stopped.
#
#   scripts/state.sh restore   # copy the state branch into the working tree
#   scripts/state.sh save MSG  # commit the current state to the state branch and push it
set -euo pipefail

# Data and the MLflow store live in AQI_HOME (see src/aqi/config.py); defaults to the repo.
HOME_DIR=${AQI_HOME:-.}
mkdir -p "$HOME_DIR"

BRANCH=state
DIR=.state
FILES=(data mlflow.db mlruns)

restore() {
  if ! git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null; then
    echo "No '$BRANCH' branch yet; run the workflow with job=bootstrap first." >&2
    exit 1
  fi
  git fetch --depth 1 origin "$BRANCH"
  git worktree add --detach "$DIR" FETCH_HEAD
  for f in "${FILES[@]}"; do
    if [ -e "$DIR/$f" ]; then rm -rf "${HOME_DIR:?}/$f"; cp -a "$DIR/$f" "$HOME_DIR/"; fi
  done
  echo "Restored state from $(git -C "$DIR" log -1 --format='%h %s')"
}

save() {
  local msg=${1:-"Update pipeline state"}
  if [ ! -f "$HOME_DIR/data/daily_raw.parquet" ]; then
    echo "No $HOME_DIR/data/daily_raw.parquet; refusing to save an empty state." >&2
    exit 1
  fi
  [ -d "$DIR" ] || git worktree add --detach "$DIR"
  # One snapshot commit, force-pushed: the branch never grows, and clones of the repo stay small.
  # Forecasts are kept as files inside the snapshot, so no history is lost that the app needs.
  git -C "$DIR" checkout -q --orphan "snapshot-$$"
  find "$DIR" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
  for f in "${FILES[@]}"; do
    if [ -e "$HOME_DIR/$f" ]; then cp -a "$HOME_DIR/$f" "$DIR/"; fi
  done
  cat > "$DIR/README.md" <<'MD'
# Pipeline state

Written by the `pipeline` GitHub Actions workflow, not by hand: the daily table,
saved forecasts, monitoring report and the MLflow store. Each run replaces this
branch with a single snapshot commit. The code lives on `main`.
MD
  git -C "$DIR" add -A
  git -C "$DIR" -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" commit -q -m "$msg"
  git -C "$DIR" push -q --force origin "HEAD:refs/heads/$BRANCH"
  echo "Saved state: $(git -C "$DIR" log -1 --format='%h %s')"
}

case "${1:-}" in
  restore) restore ;;
  save) save "${2:-}" ;;
  *) echo "usage: $0 restore|save [message]" >&2; exit 2 ;;
esac
