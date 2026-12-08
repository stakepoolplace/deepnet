#!/bin/sh
# Usage : sh run_f3rep.sh <tag> <cfg> <mode> <graine> <exemples> ; sortie f3rep/<tag>.*
T=$1; C=$2; MD=$3; S=$4; N=$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelFact train $C $MD $S $N f3rep/$T.w > f3rep/$T.log 2>&1
