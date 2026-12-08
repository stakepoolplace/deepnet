#!/bin/sh
cd /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20; . gw01/cp.env; D=$1; L=$2; shift 2
/home/eric/tools/jdk-21.0.13+9/bin/java -Xmx800m -cp "/tmp/icl-rel47:/tmp/icl-rel43m:/tmp/icl-rel33:/tmp/icl-rel32:/tmp/icl-rel31:/tmp/icl-rel30:/tmp/icl-rel29:/tmp/icl-rel28:/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Seg05 "$@" > seg04/$D/$L.log 2>&1
