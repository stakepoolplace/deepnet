#!/bin/bash
# P6-ASSOC file locale : au plus 5 processus HcmtRun locaux, priorité inchangée
source /tmp/claude-1000/s/322221957159/scratchpad/cp.env; JH=/home/eric/tools/jdk-21.0.13+9; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
while read n a1 a2 a3 a4 a5 a6 a7 kind; do
  while [ $(pgrep -fc "java.*HcmtRun") -ge 5 ]; do sleep 30; done
  if [ "$kind" = "fp" ]; then PROPS="-Dhcmt.subst2=true -Dhcmt.repdiag=true -Dhcmt.closure=true -Dhcmt.cost=true"; else PROPS="-Dhcmt.p6diag=true -Dhcmt.cost=true"; fi
  nohup $JH/bin/java -Xmx1g $PROPS -cp /tmp/icl-rel81:$CP fr.rcrn.icl.HcmtRun $a1 $a2 $a3 $a4 $a5 $a6 $a7 > $n.log 2>&1 &
  sleep 5
done < jobs_local.txt
wait; echo done > DONE_local.txt
