#!/bin/sh
# usage: run_seg01.sh LABEL COND SEED UPD [opts]
cd /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20; . gw01/cp.env; L=$1; shift; C=$1; S=$2; U=$3; shift 3
/home/eric/tools/jdk-21.0.13+9/bin/java -Xmx700m -cp "/tmp/icl-rel35:/tmp/icl-rel33:/tmp/icl-rel32:/tmp/icl-rel31:/tmp/icl-rel30:/tmp/icl-rel29:/tmp/icl-rel28:/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Seg03 $C $S $U "$@" > seg01/P1/${L}_s$S.log 2>&1
