#!/bin/bash
source ../v17/py.env
for m in "c2_diag.py ceil" "c2_diag.py state" "c2_run.py main" "c2_run.py o1" "c2_run.py rand" "c2_seq.py" "c2_diag.py unlock"; do echo "== $m $(date +%T)"; $PY $m; done
echo "== fin $(date +%T)"
