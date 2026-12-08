#!/bin/sh
# Usage : sh run_ladder.sh <régime> <graine> <échelle> ; sortie dans ladder/
R=$1; S=$2; SC=$3; JH=/home/eric/tools/jdk-21.0.13+9; CP=/tmp/icl-rel3:/tmp/icl-rel:/home/eric/git/deepnet/target/classes
$JH/bin/java -Xmx1g -cp $CP fr.rcrn.icl.RelLadder train $R $S $SC ladder/${R}_s${S}.w > ladder/${R}_s${S}.log 2>&1
