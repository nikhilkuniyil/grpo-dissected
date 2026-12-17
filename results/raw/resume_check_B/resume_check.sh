set -uo pipefail
cd /workspace/grpo-study
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=".venv/bin/python -u"
M=results/raw/resume_check_B/metrics.jsonl
echo "A start $(date -u +%T)"; $PY -m scripts.train configs/resume_check_A.json > /workspace/A.log 2>&1; echo "A rc=$? $(date -u +%T)"
du -h checkpoints/resume_check_A/resume.pt
$PY -c 'import os,time,torch; s=torch.load("checkpoints/resume_check_A/resume.pt",map_location="cpu",weights_only=True); t=time.time(); torch.save(s,"checkpoints/timing.pt"); os.sync(); print("resume save seconds", round(time.time()-t,1))'
rm -rf checkpoints/timing.pt checkpoints/resume_check_A
echo "B start $(date -u +%T)"; $PY -m scripts.train configs/resume_check_B.json > /workspace/B.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  [ -f $M ] && [ "$(wc -l < $M)" -ge 3 ] && break; sleep 2
done
kill -9 $PID; wait $PID 2>/dev/null; echo "B killed after $(wc -l < $M) logged steps $(date -u +%T)"
$PY -m scripts.train configs/resume_check_B.json --resume > /workspace/B_resume.log 2>&1; echo "B resume rc=$? $(date -u +%T)"
$PY -m scripts.compare_runs results/raw/resume_check_A results/raw/resume_check_B
grep -h gpu_mem results/raw/resume_check_*/metrics.jsonl | grep -oE '"gpu_mem_gb": [0-9.]+' | sort -k2 -n | tail -1
rm -rf checkpoints/resume_check_B
echo CHECK_DONE
