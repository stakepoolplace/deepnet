#!/usr/bin/env bash
D=experiments/benchmarks/cog-20261202/v16
$D/run.sh $D/jobs.txt $D/results.jsonl $D/done
$D/run.sh $D/g/jobs.txt $D/g/results.jsonl $D/g/done
