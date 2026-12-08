#!/usr/bin/env bash
# v13 oracle-injection experiment: jobs "env seed mode oracle label"; classes in experiments/benchmarks/cog-20261202/classes-v13 (frozen for this experiment)
cd /home/eric/git/deepnet
export CP="experiments/benchmarks/cog-20261202/classes-v13:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D=experiments/benchmarks/cog-20261202
xargs -P 4 -L 1 bash -c 'if [ "$3" = "1" ]; then S=$(mktemp); cp $D/oracle/store-$0.txt $S; export ARC_CONCEPT_STORE=$S; fi; timeout 600 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{" | sed "s/^{/{\"label\":\"$4\",/" >> $D/v13/results.jsonl; [ -n "$S" ] && rm -f $S' < $D/v13/jobs.txt
echo DONE > $D/v13/done
