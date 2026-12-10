# aasist-weights.bin(float32) → weights.c (aasist.wasm에 가중치를 데이터로 넣기 위함)
# 아티팩트 서버가 .bin 파일을 받지 않아(415) 가중치를 wasm 안에 포함시킴
import sys, numpy as np
w = np.fromfile(sys.argv[1], '<f4')
with open(sys.argv[2], 'w') as f:
    f.write('// AASIST 가중치 (clovaai/aasist, MIT) — 자동 생성\n__attribute__((aligned(16))) static const float W[%d] = {\n' % len(w))
    for i in range(0, len(w), 8): f.write(','.join('%.9g' % v for v in w[i:i + 8]) + ',\n')
    f.write('};\n__attribute__((export_name("weights"))) const float *weights(void) { return W; }\n'
            '__attribute__((export_name("nweights"))) int nweights(void) { return %d; }\n' % len(w))
