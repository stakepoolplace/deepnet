#!/bin/sh
# Usage : sh run_fact.sh <tag> <spec> <mode> <graine> <exemples> ; sortie fact/<tag>.*
T=$1; SP=$2; MD=$3; S=$4; N=$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelFact train $SP $MD $S $N fact/$T.w > fact/$T.log 2>&1
