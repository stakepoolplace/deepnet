#!/bin/sh
# Usage : sh run_abs01.sh <étiquette> <cond> <graine> <total> <dossier> [options k=v ...]   (préenregistrement ABS-01)
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; L=$1; C=$2; S=$3; T=$4; D=$5; shift 5; mkdir -p $D
$JH/bin/java -Xmx700m -cp "/tmp/icl-rel25:$CPG" fr.rcrn.icl.Abs01 $C $S $T "$@" > $D/${L}_s$S.log 2>&1
