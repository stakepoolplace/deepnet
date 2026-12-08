#!/bin/sh
# Usage : sh run_comp3.sh <tache> <arch> <graine> <exemples> <lot> <lr> <idFirst> ; sortie comp3b/
T=$(echo "$1" | tr ':' '_')_$2_s$3_b$5_lr$6_c$7; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel15:/tmp/icl-rel14:/tmp/icl-rel13:/tmp/icl-rel12:/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx500m -cp $CP fr.rcrn.icl.RelComp4 $1 $2 $3 $4 $5 $6 $7 > comp3b/$T.log 2>&1
