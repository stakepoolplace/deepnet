#!/bin/sh
# Usage : sh run_lat.sh <cond> <n> <cfg> <graine> <exemples> ; sortie lat/
JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel10:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelLat $1 $2 $3 $4 $5 > lat/$1_n$2_$3_s$4.log 2>&1
