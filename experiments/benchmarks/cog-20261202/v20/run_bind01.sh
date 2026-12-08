#!/bin/sh
# Usage : sh run_bind01.sh <modèle> <graine> <pas> <dossier>
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $4
$JH/bin/java -Xmx500m -cp "/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Bind01 $1 $2 $3 > $4/$1_s$2.log 2>&1
