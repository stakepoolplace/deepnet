#!/bin/sh
# Usage : sh run_comp4.sh <partition> <arch> <graine> ; sortie comp4/
T=$1_$2_s$3; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel16:/tmp/icl-rel15:/tmp/icl-rel14:/tmp/icl-rel13:/tmp/icl-rel12:/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1100m -cp $CP fr.rcrn.icl.RelComp5 $1 $2 $3 300000 25000 32 0.001 > comp4/$T.log 2>&1
