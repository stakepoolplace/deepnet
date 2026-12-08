#!/bin/sh
cd /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20; . gw01/cp.env; L=$1; U=$2; shift 2
/home/eric/tools/jdk-21.0.13+9/bin/java -Xmx700m -cp "/tmp/icl-rel36:/tmp/icl-rel35:/tmp/icl-rel33:/tmp/icl-rel32:/tmp/icl-rel31:/tmp/icl-rel30:/tmp/icl-rel29:/tmp/icl-rel28:/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.MlcS1Diag train 1 $U "$@" > mlcs/S1diag/$L.log 2>&1
