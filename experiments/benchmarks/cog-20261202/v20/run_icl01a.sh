#!/bin/sh
# ICL-01a : 5 initialisations × {B, C, D, DAD}, 40 000 séquences chacune, puis évaluation à poids figés. Usage : sh run_icl01a.sh <répertoire de sortie>
OUT=$1; mkdir -p $OUT/ev; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-final:/home/eric/git/deepnet/target/classes
jobs=""; for c in DAD D C B; do for s in 1 2 3 4 5; do jobs="$jobs $c:$s"; done; done
echo $jobs | tr ' ' '\n' | xargs -P 8 -I{} sh -c 'c=$(echo {} | cut -d: -f1); s=$(echo {} | cut -d: -f2); '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool train $c $s 40000 '"$OUT"'/${c}_${s}.w > '"$OUT"'/train_${c}_${s}.log 2>&1; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool eval '"$OUT"'/${c}_${s}.w $c $s '"$OUT"'/ev/eval_${c}_${s}.jsonl > '"$OUT"'/eval_${c}_${s}.log 2>&1'
