#!/usr/bin/env bash
# v15 runner: run.sh <jobs file> <results file> <done file> ; jobs "env seed mode oracle label" ; classes frozen in classes-v15
cd /home/eric/git/deepnet; D=experiments/benchmarks/cog-20261202
export CP="$D/classes-v15:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D R=$2
xargs -P 4 -L 1 bash -c 'unset ARC_ORACLE_FILE ARC_CONCEPT_STORE ARC_PLAN_TRACE ARC_CONCEPT_TRACE; if [ "$3" = "1" ]; then export ARC_ORACLE_FILE=$D/v14/oracle/files/$0.txt; fi; timeout 900 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cogd_gen.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{" | sed "s/^{/{\"label\":\"$4\",/" >> $R' < $1
echo DONE > $3
