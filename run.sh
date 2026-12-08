#!/bin/sh
set -eu
test -s tiny.engine || /usr/src/tensorrt/bin/trtexec --onnx=tiny.onnx --saveEngine=tiny.engine --workspace=256 --fp16 --buildOnly > build.log 2>&1
binding=$(python3 benchmark_input.py)
/usr/src/tensorrt/bin/trtexec --loadEngine=tiny.engine --loadInputs="$binding:input.bin" --streams=1 --warmUp=1000 --duration=10 > benchmark.log 2>&1
python3 evaluate.py > result.json
cat result.json
