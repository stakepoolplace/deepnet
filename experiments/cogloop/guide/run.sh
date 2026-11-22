#!/bin/bash
# Usage : experiments/cogloop/guide/run.sh <Classe> [args...]  (calcul lourd sous flock, 3 fils, copie PRIVEE de target/classes ; JAVA_OPTS_EXTRA pour -D...)
set -e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
CP=${DEEPNET_CP:-/home/eric/.claude/jobs/9cba98b1/tmp/cp.txt}
COPY=$(mktemp -d /tmp/deepnet-guide-classes.XXXXXX); cp -r target/classes/. "$COPY"
exec flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 $JAVA_OPTS_EXTRA -cp "$COPY:$(cat $CP)" "fr.rcrn.cogloop.guide.$1" "${@:2}"
