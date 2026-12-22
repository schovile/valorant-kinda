#!/bin/bash
# halfstep.sh SHOT PIXELS render-command...   renders true in-betweens for the steps of a finished shot that move more than PIXELS
n=$1; lim=$2; shift 2; python halflist.py "$n" "$lim" || exit 1
if [ -s "out/$n/half.txt" ]; then HALF="out/$n/half.txt" "$@"; else echo "no fast steps"; echo DONE; fi
