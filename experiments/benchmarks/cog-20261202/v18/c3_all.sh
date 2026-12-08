#!/bin/bash
source ../v17/py.env
export C2DATA=/tmp/claude-1000/-home-eric-git-deepnet/b781b065-12bf-4e43-bb5b-5deea3224a16/scratchpad/c3data
for m in "c3_ceil.py" "c3_auditrun.py" "c3_dissoc.py" "c3_run.py results-c3-run.jsonl 100,400 11,12,13"; do echo "== $m $(date +%T)"; if [[ "$m" == c3_run.py* ]]; then C2SALT=C3 $PY $m; else $PY $m; fi; done
echo "== fin $(date +%T)"
