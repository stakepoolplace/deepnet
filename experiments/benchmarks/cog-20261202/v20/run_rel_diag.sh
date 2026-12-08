#!/bin/sh
# ICL-01a″ diagnostic (graine d'entraînement 91, instruments 777) : M0, M1, M2 (wPol 0.25/0.5/0.75), M0S. Usage : sh run_rel_diag.sh <sortie>
OUT=$1; mkdir -p $OUT; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel:/home/eric/git/deepnet/target/classes
printf "M0 0.5\nM1 0.5\nM2 0.25\nM2 0.5\nM2 0.75\nM0S 0.5\n" | xargs -P 6 -L 1 sh -c 'm=$0; w=$1; tag=${m}_$w; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.RelTool train $m 91 40000 '"$OUT"'/$tag.w $w > '"$OUT"'/train_$tag.log 2>&1; '"$JH"'/bin/java -Xmx1g -cp '"$CP"' fr.rcrn.icl.RelTool eval '"$OUT"'/$tag.w $m 91 '"$OUT"'/eval_$tag.jsonl 777 40 > '"$OUT"'/eval_$tag.log 2>&1'
