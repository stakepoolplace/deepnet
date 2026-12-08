#!/bin/bash
# CLOSURE/STAB file locale : au plus 5 processus HcmtRun locaux au total, priorité inchangée ; démarre après la file JOINT étape 0
source /tmp/claude-1000/s/322221957159/scratchpad/cp.env; JH=/home/eric/tools/jdk-21.0.13+9; D=$(cd "$(dirname "$0")" && pwd); cd "$D"; J=$(cd "$D/../joint0" && pwd)
while [ $(ls $J/*.log 2>/dev/null | wc -l) -lt $(wc -l < $J/jobs.txt) ]; do sleep 30; done
while read n args; do
  while [ $(pgrep -fc "java.*HcmtRun") -ge 5 ]; do sleep 30; done
  nohup $JH/bin/java -Xmx1g -Dhcmt.closure=true -Dhcmt.repdiag=true -Dhcmt.subst2=true -Dhcmt.cost=true -cp /tmp/icl-rel81:$CP fr.rcrn.icl.HcmtRun $args > $n.log 2>&1 &
  sleep 5
done < jobs_local.txt
wait; echo done > DONE_local.txt
