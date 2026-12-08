#!/bin/sh
# pilote de capacité/budget (graine 91). Usage : sh run_rel_pilot2.sh <sortie> <modèle> <nSeq> <d> <couches> <dff> <tag>
OUT=$1; M=$2; N=$3; DD=$4; LL=$5; FF=$6; T=$7; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel:/home/eric/git/deepnet/target/classes; mkdir -p $OUT
PR="-Drel.d=$DD -Drel.layers=$LL -Drel.dff=$FF"; DN=nodense; [ "$M" != "M0" ] && DN=dense
$JH/bin/java -Xmx1g $PR -cp $CP fr.rcrn.icl.RelTool train $M 91 $N $OUT/$T.w 0.5 $DN > $OUT/train_$T.log 2>&1
$JH/bin/java -Xmx1g $PR -cp $CP fr.rcrn.icl.RelTool eval $OUT/$T.w $M 91 $OUT/eval_$T.jsonl 777 40 > $OUT/ev_$T.log 2>&1
