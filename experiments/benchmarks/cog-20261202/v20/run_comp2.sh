#!/bin/sh
# Usage : sh run_comp2.sh diag <tache> <arch> <graine> <exemples> ; sh run_comp2.sh main <partition> <arch> <graine> <exemples> <pool> <partage> ; sorties comp2/
JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel13:/tmp/icl-rel12:/tmp/icl-rel11:/tmp/icl-rel9:/tmp/icl-rel7:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
if [ "$1" = diag ]; then T=diag_$2_$3_s$4; $JH/bin/java -Xmx700m -cp $CP fr.rcrn.icl.RelComp2 diag $2 $3 $4 $5 comp2/$T.w > comp2/$T.log 2>&1
else T=main_$2_$3_s$4_n$5_p$6_sh$7; $JH/bin/java -Xmx1800m -cp $CP fr.rcrn.icl.RelComp2 main $2 $3 $4 $5 $6 $7 comp2/$T.w > comp2/$T.log 2>&1; fi
