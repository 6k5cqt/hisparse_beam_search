#!/usr/bin/env bash
set -Eeuo pipefail
source configs/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_HOME=/usr/local/cuda PYTHONPATH="$AISYS_ROOT/src" TZ=Asia/Seoul
headers="$XDG_CACHE_HOME/python-dev/usr/include"
if [[ -f "$headers/python3.12/Python.h" ]]; then
    export CPATH="$headers/python3.12:$headers:${CPATH:-}"
fi
mkdir -p runs/beam4-abcde
exec 9>runs/beam4-abcde/pipeline.lock
flock -n 9 || exit 75
beam4_stage=evaluation
finish_beam4() {
    local beam4_code=$?
    trap - EXIT
    .venv-quest/bin/python - "$beam4_code" "$beam4_stage" <<'PY_END'
import json,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('runs/beam4-abcde')
v=dict(completed=sys.argv[1]=='0' and sys.argv[2]=='complete',exit_code=int(sys.argv[1]),last_stage=sys.argv[2],updated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
(root/'pipeline-exit.json').write_text(json.dumps(v,indent=2))
p=root/'progress.json';previous=json.loads(p.read_text()) if p.exists() else {}
p.write_text(json.dumps(dict(previous,stage='complete' if v['completed'] else 'failed',**v),indent=2))
PY_END
    exit "$beam4_code"
}
trap finish_beam4 EXIT
.venv-quest/bin/python -u src/beam4_eval.py > runs/beam4-abcde/evaluation.log 2>&1
beam4_stage=analysis
.venv-quest/bin/python src/summarize_beam4.py > runs/beam4-abcde/analysis.log 2>&1
beam4_stage=figures
.venv/bin/python src/render_beam4.py > runs/beam4-abcde/figures.log 2>&1
beam4_stage=report
.venv-quest/bin/python src/build_beam4_report.py > runs/beam4-abcde/report.log 2>&1
beam4_stage=validation
.venv-quest/bin/python - <<'PY_CHECK'
import json,hashlib,re
from pathlib import Path
root=Path('runs/beam4-abcde')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=read(root/'summary.json')
assert s['complete'] and s['primary_width']==4 and s['completed_primary_cases']==12790
assert s['new_full_jobs']==10232 and s['reused_primary_a']==2558 and s['latency_measured_runs']==1800
assert read(root/'smoke-pass.json')['passed']
assert read(root/'timing-complete.json')['warmups']==600
for p,digest in read(root/'setup.json')['source_sha256'].items():assert sha(p)==digest,p
for row in read(root/'reuse-manifest.json'):
    assert sha(row['path'])==row['sha256'],row['path']
    assert sha(Path(row['path']).with_suffix('.npz'))==row['trace_sha256']
for q in s['quality']:
    if q['group']=='all':
        assert q['completed']==(1024 if q['benchmark']=='countdown' else 1534)
        assert q['scorable']==(1024 if q['benchmark']=='countdown' else 1530)
for name in ('quality','memory-transfer','latency-scaling','output-parity'):
    for ext in ('png','pdf','svg'):assert (root/'figures'/f'{name}.{ext}').stat().st_size>1000
for name in ('17-shared-kv-attention-research.md','19-beam4-abcde.md'):
    report=Path('reports')/name
    for target in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if not target.startswith('https:'):assert (report.parent/target).exists(),target
print('Beam4 primary: 12,790 full cases, 1,800 clean timing runs, frozen reuse, numerical smoke, reports and figures verified')
PY_CHECK
beam4_stage=complete
