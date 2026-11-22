#!/bin/bash
# Usage : experiments/cogloop/diag/run.sh <Classe> [args...]  (calcul lourd sous flock, 3 fils, copie PRIVEE de target/classes)
set -e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
CP=${DEEPNET_CP:-/home/eric/.claude/jobs/9cba98b1/tmp/cp.txt}
COPY=$(mktemp -d /tmp/deepnet-diag-classes.XXXXXX); cp -r target/classes/. "$COPY"
exec flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 -cp "$COPY:$(cat $CP)" "fr.rcrn.cogloop.diag.$1" "${@:2}"
