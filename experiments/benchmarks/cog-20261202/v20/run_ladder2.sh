#!/bin/sh
# Usage : sh run_ladder2.sh <tag> <régime> <graine> <échelle> "<options JVM>" ; sortie ladder/<tag>.*
T=$1; R=$2; S=$3; SC=$4; OPT=$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g $OPT -cp $CP fr.rcrn.icl.RelLadder train $R $S $SC ladder/$T.w > ladder/$T.log 2>&1
