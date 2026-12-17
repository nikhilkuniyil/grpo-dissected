#!/usr/bin/env bash
# Fallback for machines that cannot reach huggingface.co (seen on one rented host): download the pinned model files
# from a mirror that redirects to Hugging Face's file servers, and accept ONLY files whose SHA-256 matches
# configs/model_sha256.txt (recorded from the verified copy). Needs no credentials. Run from grpo-study.
#   bash scripts/fetch_model_mirror.sh            # download what is missing
#   bash scripts/fetch_model_mirror.sh --verify   # only check files already present
set -uo pipefail
REPO=allenai/OLMo-2-0425-1B REV=a1847dff35000b4271fa70afc5db10fd29fedbdf
HOME_DIR=${HF_HOME:-$PWD/.hf_cache}
D="$HOME_DIR/hub/models--allenai--OLMo-2-0425-1B/snapshots/$REV"
mkdir -p "$D"; cd "$D"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
pids=()
while read -r want f; do
  if [ -f "$f" ] && [ "$(sha "$f")" = "$want" ]; then continue; fi
  [ "${1:-}" = "--verify" ] && { echo "MISSING OR WRONG: $f"; exit 1; }
  rm -f "$f"
  curl -4 -sSfL --retry 8 --retry-all-errors -o "$f" "https://hf-mirror.com/$REPO/resolve/$REV/$f" &
  pids+=($!)
done < "$OLDPWD/configs/model_sha256.txt"
for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
bad=0
while read -r want f; do [ "$(sha "$f" 2>/dev/null)" = "$want" ] || { echo "HASH MISMATCH: $f"; bad=1; }; done < "$OLDPWD/configs/model_sha256.txt"
[ $bad = 0 ] && echo "MODEL FILES VERIFIED" || exit 1
