#!/usr/bin/env bash
set -Eeuo pipefail
source configs/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda PYTHONPATH="$AISYS_ROOT/src" TZ=Asia/Seoul
headers="$XDG_CACHE_HOME/python-dev/usr/include"
if [[ -f "$headers/python3.12/Python.h" ]]; then
    export CPATH="$headers/python3.12:$headers:${CPATH:-}"
fi
mkdir -p runs/background-beam-1248
exec 9>runs/background-beam-1248/pipeline.lock
flock -n 9 || exit 75
beam_power2_stage=evaluation
finish_beam_power2() {
    local beam_power2_code=$?
    trap - EXIT
    .venv-quest/bin/python - "$beam_power2_code" "$beam_power2_stage" <<'PY_END'
import json,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('runs/background-beam-1248')
v=dict(completed=sys.argv[1]=='0' and sys.argv[2]=='complete',exit_code=int(sys.argv[1]),last_stage=sys.argv[2],updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
(root/'pipeline-exit.json').write_text(json.dumps(v,indent=2))
if v['completed']:
    (root/'progress.json').write_text(json.dumps(dict(stage='complete',**v),indent=2))
else:
    p=root/'progress.json'
    previous=json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps(dict(previous,stage='failed',**v),indent=2))
PY_END
    exit "$beam_power2_code"
}
trap finish_beam_power2 EXIT
.venv-quest/bin/python -u src/beam_power2_eval.py run > runs/background-beam-1248/evaluation.log 2>&1
beam_power2_stage=analysis
.venv-quest/bin/python src/summarize_beam_power2.py > runs/background-beam-1248/analysis.log 2>&1
beam_power2_stage=figures
.venv/bin/python src/render_beam_power2.py > runs/background-beam-1248/figures.log 2>&1
beam_power2_stage=validation
.venv-quest/bin/python - <<'PY_CHECK'
import json,re
from pathlib import Path
root=Path('runs/background-beam-1248')
s=json.loads((root/'summary.json').read_text())
assert s['complete'] and s['completed_jobs']==10232 and s['new_jobs']==5116 and s['reused_jobs']==5116
for q in s['quality']:
    if q['group']=='all':
        assert q['completed']==(1024 if q['benchmark']=='countdown' else 1534)
        assert q['scorable']==(1024 if q['benchmark']=='countdown' else 1530)
for ext in ('png','pdf','svg'):assert (root/'figures'/f'quality-memory.{ext}').stat().st_size>1000
report=Path('reports/18-background-beam-1248.md')
for target in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    if not target.startswith('https:'):assert (report.parent/target).exists(),target
print('All 10,232 cases, fixed scoring denominators, immutable reuse, report and figures validated')
PY_CHECK
beam_power2_stage=complete
