#!/bin/sh
# Usage : sh run_abs03.sh <étiquette> <arch> <graine> <mises à jour> [options...]   (sortie : abs03/P3c/<étiquette>_s<graine>.log)
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; L=$1; A=$2; S=$3; U=$4; shift 4; mkdir -p /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/abs03/P3c
$JH/bin/java -Xmx700m -cp "/tmp/icl-rel32:/tmp/icl-rel31:/tmp/icl-rel30:/tmp/icl-rel29:/tmp/icl-rel28:/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Abs03 $A $S $U "$@" > /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/abs03/P3c/${L}_s$S.log 2>&1
