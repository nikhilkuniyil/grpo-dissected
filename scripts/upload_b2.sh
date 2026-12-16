#!/usr/bin/env bash
# Copy a run's model snapshots and logs to a PRIVATE Backblaze B2 bucket, then verify them.
# Run it yourself in your own SSH session:  bash scripts/upload_b2.sh BUCKET RUN_ID
# It prompts for an application key limited to that bucket; the key is kept in memory only, never written to disk.
set -euo pipefail
cd "$(dirname "$0")/.."
BUCKET=${1:?bucket name} RUN=${2:?run id}
read -rp "B2 keyID: " RCLONE_CONFIG_B2_ACCOUNT
read -rsp "B2 applicationKey (hidden): " RCLONE_CONFIG_B2_KEY; echo
export RCLONE_CONFIG_B2_TYPE=b2 RCLONE_CONFIG_B2_ACCOUNT RCLONE_CONFIG_B2_KEY
for pair in "checkpoints/$RUN:checkpoints/$RUN" "results/raw/$RUN:results/$RUN"; do
  src=${pair%%:*} dst=${pair#*:}
  rclone copy "$src" "b2:$BUCKET/$dst" --exclude 'resume.pt*' --transfers 4 --progress
  rclone check "$src" "b2:$BUCKET/$dst" --exclude 'resume.pt*' --one-way
done
echo "UPLOAD VERIFIED. Now delete the application key in the Backblaze console."
