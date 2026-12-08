#!/bin/sh
# Usage : sh run_comp.sh <partition> <graine> <exemples> <pool> <ren> ; sortie comp/<partition>_s<graine>_r<ren>.*
P=$1; S=$2; N=$3; PL=$4; R=$5; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel12:/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelComp train $P $S $N $PL $R comp/${P}_s${S}_r${R}.w > comp/${P}_s${S}_r${R}.log 2>&1
