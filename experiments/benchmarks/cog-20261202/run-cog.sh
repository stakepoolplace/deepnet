#!/usr/bin/env bash
# run-cog.sh <classes dir> <jobs file: env seed mode> <out.jsonl> [parallel]  (COG click/avatar envs; ARC_CONCEPT_STORE inherited from the environment)
cd /home/eric/git/deepnet
export CP="$1:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen
xargs -P ${4:-6} -L 1 bash -c 'timeout 600 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{"' < $2 >> $3
echo DONE >> $3.done
