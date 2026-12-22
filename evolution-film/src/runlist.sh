#!/bin/bash
# run the remaining lines of queue.txt once, then end. Finished frames are skipped, so it carries on after an interruption.
# a render only counts as finished when its log says DONE (an error inside Blender's Python still exits with code 0)
cd "$(dirname "$0")"; . venv/bin/activate; n=$(cat queue.pos 2>/dev/null || echo 0); bad=0
while l=$(sed -n "$((n+1))p" queue.txt); [ -n "$l" ]; do
  echo "[$(date +%T)] start: $l"; nice -n 10 bash -c "$l"; c=$?; g=$(sed -nE 's/.*> ([^ ]+\.log).*/\1/p' <<<"$l")
  if [ -n "$g" ] && ! grep -q DONE "$g"; then echo "[$(date +%T)] FAILED ($c): $l"; tail -2 "$g" | cut -c1-200; bad=$((bad+1)); else echo "[$(date +%T)] finished: $l"; fi
  n=$((n+1)); echo $n > queue.pos
done; echo "[$(date +%T)] LIST FINISHED, $bad failed"
