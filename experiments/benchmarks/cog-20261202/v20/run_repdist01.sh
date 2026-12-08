#!/bin/sh
# Usage : sh run_repdist01.sh <cond> <graine> <perTask> <frac> <pas> <correction 0/1> <dossier>  (préenregistrement REP-DIST-01 ; NE PAS lancer avant décision)
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $7
$JH/bin/java -Xmx700m -cp $CPG fr.rcrn.icl.RelDist $1 $2 $3 $4 $5 $6 > $7/$1_s$2_c$6.log 2>&1
