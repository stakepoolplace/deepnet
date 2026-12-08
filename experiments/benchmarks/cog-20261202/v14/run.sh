#!/usr/bin/env bash
# v14 main experiment: jobs "env seed mode oracle label"; classes frozen in classes-v14 (sha256 in addendum-freeze.md)
cd /home/eric/git/deepnet
D=experiments/benchmarks/cog-20261202
export CP="$D/classes-v14:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D
xargs -P 4 -L 1 bash -c 'unset ARC_ORACLE_FILE ARC_CONCEPT_STORE; if [ "$3" = "1" ]; then export ARC_ORACLE_FILE=$D/v14/oracle/files/$0.txt; fi; timeout 900 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cogd_gen.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{" | sed "s/^{/{\"label\":\"$4\",/" >> $D/v14/results.jsonl' < $D/v14/jobs.txt
echo DONE > $D/v14/done
