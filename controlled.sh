#!/bin/sh
set -eu
# Wait for this experiment's engine build to finish before timing.
while pgrep -x trtexec >/dev/null; do sleep 5; done
test -s nano.engine
for m in tiny nano; do
  /usr/src/tensorrt/bin/trtexec --loadEngine="$m.engine" --loadInputs=images:input.bin --streams=1 --warmUp=1000 --duration=10 > "$m.bench.log" 2>&1
done
for r in 1 2 3; do
  modes="serial pipe"
  if [ "$r" = 2 ]; then modes="pipe serial"; fi
  for m in tiny nano; do
    for mode in $modes; do
      flag=""
      if [ "$mode" = pipe ]; then flag="--pipeline"; fi
      python3 profile_detector.py "$m.engine" data "control_${m}_${mode}_$r.json" $flag
    done
  done
done
