#!/bin/bash
# JOINT étape 0 : au plus 5 processus HcmtRun locaux au total (toutes campagnes), priorité inchangée
source /tmp/claude-1000/s/322221957159/scratchpad/cp.env; JH=/home/eric/tools/jdk-21.0.13+9; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
F=$(cd "$D/../flatctl" && pwd)
# attendre que la file locale FLATCTL ait lancé tous ses travaux (évite de dépasser 5 processus)
while [ $(ls $F/*.log 2>/dev/null | wc -l) -lt $(wc -l < $F/jobs_local.txt) ]; do sleep 30; done
while read n args; do
  while [ $(pgrep -fc "java.*HcmtRun") -ge 5 ]; do sleep 30; done
  extra=""; case "$n" in *-COMP) extra="-Dhcmt.repdiag=true";; esac
  nohup $JH/bin/java -Xmx1g -Dhcmt.cost=true $extra -Dhcmt.save=$D/$n.bin -cp /tmp/icl-rel78:$CP fr.rcrn.icl.HcmtRun $args > $n.log 2>&1 &
  sleep 5
done < jobs.txt
wait; echo done > DONE_local.txt
