#!/usr/bin/env bash
# COMPLEMENT (non preregistered) H4 transfer chains with condition D: run-transfer.sh <classes dir> <out dir> [parallel]. For each (task t, seed s): store built by playing dev envs 0,1,2 of task t (v12-c, ARC_CONCEPT_STORE), then
# the validation env 6 of task t with the store (v12-c) and without (v12-d-nostore). Fresh store per chain; the store holds abstract schemas only.
cd /home/eric/git/deepnet; export CLS=$1 OUT=$2 W=$HOME/.cache/rcrn-arc3/gen; mkdir -p $OUT
chain() { t=$1; s=$2; st=$OUT/store-$t-$s.txt; rm -f $st; CPX="$CLS:target/classes:$(cat target/rcrn-classpath.txt)"
  for i in 0 1 2; do ARC_CONCEPT_STORE=$st timeout 600 java -Xmx1200m -cp "$CPX" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W cogc-$(printf %02d $t)-$i 2000 $s v12-d 2>/dev/null | grep "^{" | sed 's/^{/{"phase":"train",/' >> $OUT/results.jsonl; done
  ARC_CONCEPT_STORE=$st timeout 600 java -Xmx1200m -cp "$CPX" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W cogc-$(printf %02d $t)-6 2000 $s v12-d 2>/dev/null | grep "^{" | sed 's/^{/{"phase":"store",/' >> $OUT/results.jsonl
  timeout 600 java -Xmx1200m -cp "$CPX" fr.rcrn.arc.ArcAgent python3 $PWD/scripts/cog_gen.py $W cogc-$(printf %02d $t)-6 2000 $s v12-d-nostore 2>/dev/null | grep "^{" | sed 's/^{/{"phase":"nostore",/' >> $OUT/results.jsonl; }
export -f chain; export OUT CLS W
for t in $(seq 1 16); do for s in 1 2 3; do echo "$t $s"; done; done | xargs -P ${3:-4} -L 1 bash -c 'chain $0 $1'
echo DONE >> $OUT/done
