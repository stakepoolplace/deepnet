#!/bin/bash
# file locale FLATCTL : au plus 5 processus, priorité inchangée
source /tmp/claude-1000/s/322221957159/scratchpad/cp.env; JH=/home/eric/tools/jdk-21.0.13+9; D=$(dirname "$0"); cd "$D"
while read n args; do
  while [ $(pgrep -fc "icl-rel76:.*HcmtRun") -ge 5 ]; do sleep 20; done
  nohup $JH/bin/java -Xmx1g -Dhcmt.cost=true -Dhcmt.repdiag=true -cp /tmp/icl-rel76:$CP fr.rcrn.icl.HcmtRun $args > $n.log 2>&1 &
  sleep 2
done < jobs_local.txt
wait; echo done > DONE_local.txt
