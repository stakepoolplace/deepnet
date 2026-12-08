#!/bin/sh
# Usage : sh run_rep01.sh <tag> <cond> <graine> <perTask> <frac> <distinct>
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/mem01/cp.env
JH=/home/eric/tools/jdk-21.0.13+9
$JH/bin/java -Xmx700m -cp /tmp/icl-rel19:/tmp/icl-rel18:$CP fr.rcrn.icl.RelRep $2 $3 $4 $5 $6 1500 > rep01/$1_s$3.log 2>&1
