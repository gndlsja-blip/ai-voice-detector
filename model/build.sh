#!/usr/bin/env bash
# AASIST 가중치 추출 → weights.c 생성 → aasist.wasm 빌드 → app/ 에 복사
# 필요: git, python3(+torch, numpy), clang(wasm32 타깃) + wasm-ld
set -euo pipefail
cd "$(dirname "$0")"
[ -d aasist ] || git clone --depth 1 https://github.com/clovaai/aasist.git
python3 export_weights.py AASIST            # → AASIST.bin, AASIST.json
python3 gen_weights_c.py AASIST.bin weights.c
clang --target=wasm32 -O3 -msimd128 -nostdlib -fno-builtin \
  -Wl,--no-entry -Wl,--initial-memory=4194304 -Wl,--max-memory=536870912 \
  -o aasist.wasm aasist.c weights.c
cp aasist.wasm ../app/aasist.wasm
cp AASIST.json ../app/aasist-weights.json
echo "built: $(wc -c < aasist.wasm) bytes"
