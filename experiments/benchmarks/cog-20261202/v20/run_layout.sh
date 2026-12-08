#!/bin/sh
# Usage : sh run_layout.sh <tag> <cfg> <mode> <graine> <exemples> ; sortie layout/<tag>.*
T=$1; C=$2; MD=$3; S=$4; N=$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelLayout train $C $MD $S $N layout/$T.w > layout/$T.log 2>&1
