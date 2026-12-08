#!/bin/sh
# Usage : sh run_gw01.sh <arch> <graine> <total> <dossier>   (préenregistrement GW-01 ; NE PAS lancer avant décision)
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $4
$JH/bin/java -Xmx700m -cp $CPG fr.rcrn.icl.Gw01 $1 $2 $3 > $4/$1_s$2.log 2>&1
