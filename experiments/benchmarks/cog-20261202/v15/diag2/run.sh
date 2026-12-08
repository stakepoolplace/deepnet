#!/usr/bin/env bash
# v15 step 3/4: traced replay of X00 (learned relations, history context; behaviour identical to v13-x without the epistemic hook), ARC_PLAN_TRACE + ARC_CONCEPT_TRACE. jobs "env seed mode"
cd /home/eric/git/deepnet; D=experiments/benchmarks/cog-20261202
export CP="$D/classes-v15diag2:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D ARC_PLAN_TRACE=1 ARC_CONCEPT_TRACE=1
xargs -P 4 -L 1 bash -c 'ARC_ORACLE_FILE=$D/v14/oracle/files/$0.txt timeout 900 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cogd_gen.py $W "$0" 2000 "$1" "$2" 2>$D/v15/diag2/$0-$1.trace | grep "^{" >> $D/v15/diag2/results.jsonl' < $D/v15/diag2/jobs.txt
echo DONE > $D/v15/diag2/done
