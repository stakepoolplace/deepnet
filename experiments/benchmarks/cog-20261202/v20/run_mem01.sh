#!/bin/sh
# Usage : sh run_mem01.sh <partition> <arch> <graine> <total> <dossier>
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/mem01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $5
$JH/bin/java -Xmx900m -cp $CP fr.rcrn.icl.RelMem $1 $2 $3 $4 25000 32 0.001 > $5/$1_$2_s$3.log 2>&1
