#!/usr/bin/env bash
# Diagnostic replay (identical behaviour to the frozen classes, plus per-prediction traces on stderr): run-diag.sh <jobs file> <outdir> [parallel]
cd /home/eric/git/deepnet
export CP="experiments/benchmarks/cog-20261202/classes-diag:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen OUT=$2 ARC_CONCEPT_TRACE=1
mkdir -p $OUT
xargs -P ${3:-6} -L 1 bash -c 'timeout 600 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W "$0" 2000 "$1" "$2" 2>$OUT/$0-$1-$2.trace | grep "^{" >> $OUT/results.jsonl' < $1
echo DONE >> $OUT/done
