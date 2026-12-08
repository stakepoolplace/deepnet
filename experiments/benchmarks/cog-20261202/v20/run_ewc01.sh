#!/bin/sh
# Usage : sh run_ewc01.sh <chaine> <cond> <lambda> <gamma> <graine> ; sortie ewc01/
T=$1_$2_l$3_g$4_s$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel16:/tmp/icl-rel15:/tmp/icl-rel14:/tmp/icl-rel13:/tmp/icl-rel12:/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx800m -cp $CP fr.rcrn.icl.RelEwc run $1 $2 $3 $4 $5 > ewc01/$T.log 2>&1
