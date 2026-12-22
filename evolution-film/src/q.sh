#!/bin/bash
# sequential low-priority render queue: runs each line of queue.txt once, keeps waiting for new lines until it reads STOP
cd "$(dirname "$0")"; . venv/bin/activate; touch queue.txt; n=$(cat queue.pos 2>/dev/null || echo 0)
while true; do
  l=$(sed -n "$((n+1))p" queue.txt)
  if [ -z "$l" ]; then sleep 5; continue; fi
  [ "$l" = STOP ] && break
  echo "[$(date +%T)] start: $l"; nice -n 10 bash -c "$l"; echo "[$(date +%T)] exit $?: $l"; n=$((n+1)); echo $n > queue.pos
done
