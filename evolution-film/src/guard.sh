#!/bin/bash
# guard.sh LIMIT_MB SECONDS command...   run a test, stop it if it uses too much memory or time; prints the peak
lim=$1; sec=$2; shift 2; "$@" & p=$!; pk=0; e=$((SECONDS+sec))
while kill -0 $p 2>/dev/null; do r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$p/status 2>/dev/null); r=${r:-0}; [ $r -gt $pk ] && pk=$r
  if [ $r -gt $lim ]; then echo "GUARD: stopped at ${r} MB"; kill $p; fi; [ $SECONDS -gt $e ] && { echo "GUARD: time up"; kill $p; }; sleep .3; done; wait $p; echo "exit $? peak ${pk} MB"
