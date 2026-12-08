#!/bin/sh
cd /home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20; . gw01/cp.env; L=$1; shift
/home/eric/tools/jdk-21.0.13+9/bin/java -Xmx700m -cp "/tmp/icl-rel39:/tmp/icl-rel35:/tmp/icl-rel33:/tmp/icl-rel32:/tmp/icl-rel31:/tmp/icl-rel30:/tmp/icl-rel29:/tmp/icl-rel28:/tmp/icl-rel27:/tmp/icl-rel25:$CPG" fr.rcrn.icl.Abs03 "$@" > abs03/tree01/$L.log 2>&1
