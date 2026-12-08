#!/bin/sh
# ICL-01a′ : entraînement C2 (5 graines), diagnostic de convergence D/DAD 80 000, évaluations anti-copie des anciens modèles et de C2. Usage : sh run_icl01ap.sh <répertoire de sortie>
OUT=$1; mkdir -p $OUT/ap $OUT/ev80; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-ap:/home/eric/git/deepnet/target/classes; M=/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/icl01a-models
jobs="C2:1 C2:2 C2:3 C2:4 C2:5 D80:11 DAD80:11"; for m in DAD D C B; do for s in 1 2 3 4 5; do jobs="$jobs OLD:$m:$s"; done; done
echo $jobs | tr ' ' '\n' | xargs -P 8 -I{} sh -c '
j={}; kind=$(echo $j | cut -d: -f1);
case $kind in
 C2) s=$(echo $j | cut -d: -f2); '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.AntiCopy train2 $s 40000 '"$OUT"'/C2_$s.w > '"$OUT"'/train_C2_$s.log 2>&1; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.AntiCopy eval '"$OUT"'/C2_$s.w C2 $s '"$OUT"'/ap/eval_C2_$s.jsonl 20261204 90 30 30 60 > '"$OUT"'/eval_C2_$s.log 2>&1;;
 D80) '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool train D 11 80000 '"$OUT"'/D80.w > '"$OUT"'/train_D80.log 2>&1; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool eval '"$OUT"'/D80.w D 11 '"$OUT"'/ev80/eval_D_11.jsonl > '"$OUT"'/eval_D80.log 2>&1;;
 DAD80) '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool train DAD 11 80000 '"$OUT"'/DAD80.w > '"$OUT"'/train_DAD80.log 2>&1; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.IclTool eval '"$OUT"'/DAD80.w DAD 11 '"$OUT"'/ev80/eval_DAD_11.jsonl > '"$OUT"'/eval_DAD80.log 2>&1;;
 OLD) m=$(echo $j | cut -d: -f2); s=$(echo $j | cut -d: -f3); '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.AntiCopy eval '"$M"'/${m}_${s}.w $m $s '"$OUT"'/ap/eval_${m}_${s}.jsonl 20261204 90 30 30 60 > '"$OUT"'/eval_${m}_${s}.log 2>&1;;
esac'
