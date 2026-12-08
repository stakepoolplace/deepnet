#!/bin/sh
# Usage : sh run_lathop.sh <cond> <n> <graine> <total> <dossier>
. /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/lathop/cp.env
JH=/home/eric/tools/jdk-21.0.13+9; mkdir -p $5
$JH/bin/java -Xmx700m -cp $CPL fr.rcrn.icl.RelHop $1 $2 3 $3 $4 > $5/$1_n$2_s$3.log 2>&1
