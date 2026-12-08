#!/bin/sh
# Usage : sh run_gw02.sh <tâche> <arch> <graine> <total> <régime> <lr> <dossier>   (préenregistrement GW-02)
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $7
$JH/bin/java -Xmx700m -cp "/tmp/icl-rel26:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Gw02 $1 $2 $3 $4 regime=$5 lr=$6 > $7/$1_$2_$5_lr$6_s$3.log 2>&1
