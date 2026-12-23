#!/usr/bin/env bash
# Run from the actual WSL ~/vla-correction repository. Stages only; no commit/push.
set -euo pipefail
cd "$HOME/vla-correction"
[[ "$(pwd -P)" == "$(cd "$(git rev-parse --show-toplevel)" && pwd -P)" ]] || { echo 'Not at repository root'; exit 1; }
git diff --cached --quiet || { echo 'Existing staged changes: review them first. No new staging performed.'; exit 1; }
for f in VLA_HANDOFF_2026-12-23.md rollout_pan_elbow_settle.py jacobian_keyboard_session.py jacobian_independent.py topcam_detect.py rollout_quant.py quant_compat.py quantize_smolvla.py jacobian_runs/elbow_positive01/positive_result.json jacobian_runs/pan_elbow_target01/target/sample.json; do
  [[ -f "$f" && ! -L "$f" ]] || { echo "Required file missing/not regular: $f"; exit 1; }
done
# Do not stage an old, unpatched keyboard session as the actual experimental source.
grep -q 'fixed_scene_confirmed' jacobian_keyboard_session.py || { echo 'Expected locally patched keyboard08 vision source; stop and recover actual local file.'; exit 1; }
shopt -s nullglob
paths=()
add_path() {
  local f=$1
  [[ -f "$f" && ! -L "$f" ]] || return 0
  if (( $(stat -c '%s' -- "$f") > 2097152 )); then printf 'SKIP (>2 MiB): %s\n' "$f"; return 0; fi
  paths+=("$f")
}
for f in VLA_HANDOFF_2026-12-23.md stage_vla_handoff.sh \
  rollout_pan_elbow_settle.py rollout_pan_elbow_handoff.py rollout_pan_elbow.py \
  rollout_pan_manual.py rollout_pan_nohome.py rollout_pan_integrated.py \
  pan_elbow_validate_adaptive.py pan_elbow_validate.py elbow_positive.py \
  elbow_pilot.py elbow_resume.py pan_validate_once.py jacobian_keyboard_session.py \
  jacobian_independent.py jacobian_leader_session.py jacobian_pilot.py \
  fix_jacobian_vision.py fix_jacobian_occlusion.py topcam_detect.py arm_current_pose.py \
  rollout_quant.py quant_compat.py quantize_smolvla.py; do
  add_path "$f"
done
for d in jacobian_runs/keyboard08 jacobian_runs/pan_target01 jacobian_runs/pan_validate01 \
  jacobian_runs/elbow01 jacobian_runs/elbow02 jacobian_runs/elbow_positive01 \
  jacobian_runs/pan_elbow_target01 jacobian_runs/pan_elbow_validate* \
  pan_runs/pan_elbow_integrated* pan_runs/integrated*; do
  [[ -d "$d" && ! -L "$d" ]] || continue
  while IFS= read -r -d '' f; do add_path "$f"; done < <(
    find "$d" -type d -name _vision_debug -prune -o -type f \( \
      -name sample.json -o -name jacobian.json -o -name pan_only.json -o \
      -name positive_result.json -o -name elbow_result.json -o -name validation.json -o \
      -name correction.json -o -name trace.jsonl -o -name latency.csv -o -name 'failed_*.json' \) -print0)
done
printf '\nFiles selected for staging (review before commit):\n'
printf '  %s\n' "${paths[@]}"
# Force only explicitly allowlisted small files, in case run directories are ignored.
git add -f -- "${paths[@]}"
printf '\n=== Staged changes ===\n'
git diff --cached --stat
git status --short
printf '\nReview git diff --cached and remote visibility. No commit or push has been performed.\n'
