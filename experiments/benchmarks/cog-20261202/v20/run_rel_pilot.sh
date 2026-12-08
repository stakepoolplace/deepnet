#!/bin/sh
# pilote de faisabilité (graine 91, 100 000 séquences) : un modèle par processus. Usage : sh run_rel_pilot.sh <sortie> <modèle> <wPol> <dense|nodense>
OUT=$1; M=$2; W=$3; D=$4; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel:/home/eric/git/deepnet/target/classes; mkdir -p $OUT
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelTool train $M 91 100000 $OUT/$M.w $W $D > $OUT/train_$M.log 2>&1
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelTool eval $OUT/$M.w $M 91 $OUT/eval_$M.jsonl 777 40 > $OUT/ev_$M.log 2>&1
