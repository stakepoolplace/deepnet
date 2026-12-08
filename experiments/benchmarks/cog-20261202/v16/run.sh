#!/usr/bin/env bash
# v16 runner: run.sh <jobs> <results> <done> ; jobs "env seed mode oracle(0/1) wrongstore(0/1) label" ; classes frozen in classes-v16 ; all paths relative to the repo root
cd /home/eric/git/deepnet; D=experiments/benchmarks/cog-20261202
export CP="$D/classes-v16:target/classes:$(cat target/rcrn-classpath.txt)" W=$HOME/.cache/rcrn-arc3/gen D R=$2
xargs -P 4 -L 1 bash -c 'unset ARC_ORACLE_FILE ARC_CONCEPT_STORE ARC_PLAN_TRACE ARC_CONCEPT_TRACE; if [ "$3" = "1" ]; then export ARC_ORACLE_FILE=$D/v14/oracle/files/$0.txt; fi; if [ "$4" = "1" ]; then S=$(mktemp); cp $D/v16/wrongstore/$0.txt $S; export ARC_CONCEPT_STORE=$S; fi; timeout 900 java -Xmx1200m -cp "$CP" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cogd_gen.py $W "$0" 2000 "$1" "$2" 2>/dev/null | grep "^{" | sed "s/^{/{\"label\":\"$5\",/" >> $R; [ -n "$S" ] && rm -f $S' < $1
echo DONE > $3
