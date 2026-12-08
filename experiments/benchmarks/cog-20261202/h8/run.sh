#!/usr/bin/env bash
# H8 non-regression of v12-d on ARC development games (generated: 180 runs, real graines 4-8: 60 runs); compared with v9 results of the same seeds.
cd /home/eric/git/deepnet
export CP="experiments/benchmarks/cog-20261202/classes:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen A=$HOME/.cache/rcrn-arc3 D=experiments/benchmarks/cog-20261202/h8
xargs -P 3 -L 1 bash -c 'timeout 600 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/arc3_gen2.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{"' < $D/jobs-gen.txt >> $D/results-gen.jsonl
xargs -P 3 -L 1 bash -c 'timeout 1800 java -Xmx1500m -cp "$CP" fr.rcrn.arc.ArcAgent $A/venv/bin/python $PWD/scripts/arc3_bridge2.py $A/arc "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{"' < $D/jobs-real.txt >> $D/results-real.jsonl
echo DONE > $D/done
