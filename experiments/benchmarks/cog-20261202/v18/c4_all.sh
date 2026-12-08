#!/bin/bash
source ../v17/py.env
export C2DATA=/tmp/claude-1000/-home-eric-git-deepnet/b781b065-12bf-4e43-bb5b-5deea3224a16/scratchpad/c4data
echo "== synth $(date +%T)"; $PY c4_synth.py
echo "== run $(date +%T)"; C2SALT=C4 $PY c4_run.py results-c4-run.jsonl 11,12,13
echo "== fin $(date +%T)"
