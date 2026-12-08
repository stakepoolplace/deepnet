#!/bin/sh
# Usage : sh run_mlc01.sh <étiquette> <régime> <graine> <épisodes> <org> <dossier>
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $6
$JH/bin/java -Xmx900m -cp "/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Mlc01 $2 $3 $4 org=$5 > $6/$1_s$3.log 2>&1
