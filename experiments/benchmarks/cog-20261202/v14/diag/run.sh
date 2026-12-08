#!/usr/bin/env bash
# v14 step 2 (oracle diagnosis): replays X-oracle of v13 (identical behaviour) with per-prediction traces. jobs "env seed mode"
cd /home/eric/git/deepnet; D=experiments/benchmarks/cog-20261202
export CP="$D/classes-v14diag:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D ARC_CONCEPT_TRACE=1
xargs -P 5 -L 1 bash -c 'S=$(mktemp); cp $D/oracle/store-$0.txt $S; export ARC_CONCEPT_STORE=$S; timeout 600 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W "$0" 2000 "$1" "$2" 2>$D/v14/diag/$0-$1.trace | grep "^{" >> $D/v14/diag/results.jsonl; rm -f $S' < $D/v14/diag/jobs.txt
echo DONE > $D/v14/diag/done
