// AASIST 앞단(싱크 필터 + 잔차 합성곱 6단) — WebAssembly SIMD 구현
// 원본: clovaai/aasist (MIT). 결과는 PyTorch 원본과 대조 검증함.
#include <wasm_simd128.h>

typedef float f32;
typedef v128_t v;

// ---------------------------------------------------------------- 메모리 (단순 bump 할당)
extern unsigned char __heap_base;
static unsigned long heap_top = 0;
__attribute__((export_name("mark"))) unsigned long mark(void) {
  if (!heap_top) heap_top = ((unsigned long)&__heap_base + 15) & ~15ul;
  return heap_top;
}
__attribute__((export_name("reset"))) void reset(unsigned long m) { heap_top = m; }
__attribute__((export_name("alloc"))) f32 *alloc(int nfloats) {
  unsigned long p = mark();
  unsigned long end = p + (((unsigned long)nfloats * 4 + 15) & ~15ul);
  unsigned long have = __builtin_wasm_memory_size(0) * 65536ul;
  if (end > have) {
    if (__builtin_wasm_memory_grow(0, (end - have + 65535) / 65536) == (unsigned long)-1) return 0;
  }
  heap_top = end;
  return (f32 *)p;
}
static void zero(f32 *p, int n) { for (int i = 0; i < n; i++) p[i] = 0.f; }

// ---------------------------------------------------------------- SELU (expf 자체 구현)
static inline f32 expf_(f32 x) {
  if (x < -87.f) return 0.f;
  if (x > 88.f) x = 88.f;
  f32 kf = __builtin_floorf(x * 1.44269504089f + 0.5f);
  f32 r = x - kf * 0.693145751953125f - kf * 1.428606765330187e-06f;
  f32 p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
  int k = (int)kf;
  union { unsigned u; f32 f; } s; s.u = (unsigned)(k + 127) << 23;
  return p * s.f;
}
static const f32 SA = 1.6732632423543772f, SS = 1.0507009873554805f;
static inline f32 selu(f32 x) { return x > 0.f ? SS * x : SS * SA * (expf_(x) - 1.f); }

// ---------------------------------------------------------------- 합성곱 커널 (커널 높이 KH, 폭 3)
// out[co][r][j] = bias[co] + Σ_ci Σ_kh Σ_kw w[co][ci][kh][kw] * in[ci][r+kh][j+kw]
// 출력 4채널 × 8열을 레지스터에 묶어 계산 (outW는 8의 배수, Cout은 4의 배수)
static void conv(const f32 *in, int Cin, int inCh, int inRow, int KH,
                 const f32 *w, const f32 *bias, int Cout,
                 f32 *out, int outCh, int outRow, int rows, int outW) {
  int wco = Cin * KH * 3;
  for (int co = 0; co < Cout; co += 4) {
    const f32 *w0 = w + co * wco, *w1 = w0 + wco, *w2 = w1 + wco, *w3 = w2 + wco;
    v b0 = wasm_f32x4_splat(bias[co]), b1 = wasm_f32x4_splat(bias[co + 1]),
      b2 = wasm_f32x4_splat(bias[co + 2]), b3 = wasm_f32x4_splat(bias[co + 3]);
    for (int r = 0; r < rows; r++) {
      f32 *o0 = out + co * outCh + r * outRow, *o1 = o0 + outCh, *o2 = o1 + outCh, *o3 = o2 + outCh;
      for (int j = 0; j < outW; j += 8) {
        v a0 = b0, a1 = b1, a2 = b2, a3 = b3, c0 = b0, c1 = b1, c2 = b2, c3 = b3;
        int wi = 0;
        for (int ci = 0; ci < Cin; ci++) {
          for (int kh = 0; kh < KH; kh++, wi += 3) {
            const f32 *p = in + ci * inCh + (r + kh) * inRow + j;
            v x0 = wasm_v128_load(p), x1 = wasm_v128_load(p + 1), x2 = wasm_v128_load(p + 2);
            v y0 = wasm_v128_load(p + 4), y1 = wasm_v128_load(p + 5), y2 = wasm_v128_load(p + 6);
#define ACC(A, C, W) { v k0 = wasm_v128_load32_splat(W + wi), k1 = wasm_v128_load32_splat(W + wi + 1), k2 = wasm_v128_load32_splat(W + wi + 2); \
            A = wasm_f32x4_add(A, wasm_f32x4_add(wasm_f32x4_mul(k0, x0), wasm_f32x4_add(wasm_f32x4_mul(k1, x1), wasm_f32x4_mul(k2, x2)))); \
            C = wasm_f32x4_add(C, wasm_f32x4_add(wasm_f32x4_mul(k0, y0), wasm_f32x4_add(wasm_f32x4_mul(k1, y1), wasm_f32x4_mul(k2, y2)))); }
            ACC(a0, c0, w0) ACC(a1, c1, w1) ACC(a2, c2, w2) ACC(a3, c3, w3)
          }
        }
        wasm_v128_store(o0 + j, a0); wasm_v128_store(o0 + j + 4, c0);
        wasm_v128_store(o1 + j, a1); wasm_v128_store(o1 + j + 4, c1);
        wasm_v128_store(o2 + j, a2); wasm_v128_store(o2 + j + 4, c2);
        wasm_v128_store(o3 + j, a3); wasm_v128_store(o3 + j + 4, c3);
      }
    }
  }
}
static inline int pad8(int n) { return (n + 7) & ~7; }

// ---------------------------------------------------------------- 앞단: 싱크 필터 → |x| → 3×3 최대풀링 → BN → SELU
// x: 64600(+256 여유 0) / sinc: 72×129 (70개 + 0 채움) / out: 23 × W (W = (64600-128)/3)
#define NS 64600
#define KS 129
#define QT 128
__attribute__((export_name("front")))
void front(const f32 *x, const f32 *sinc, f32 bnS, f32 bnB, f32 *out) {
  int T = NS - KS + 1, W = T / 3;
  unsigned long m = mark();
  int tw = QT * 3;
  f32 *buf = alloc(72 * tw);
  for (int q0 = 0; q0 < W; q0 += QT) {
    int q1 = q0 + QT < W ? q0 + QT : W, t0 = q0 * 3;
    for (int f = 0; f < 72; f += 4) {
      const f32 *h0 = sinc + f * KS, *h1 = h0 + KS, *h2 = h1 + KS, *h3 = h2 + KS;
      for (int j = 0; j < tw; j += 8) {
        v a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0;
        const f32 *p = x + t0 + j;
        for (int k = 0; k < KS; k++) {
          v x0 = wasm_v128_load(p + k), y0 = wasm_v128_load(p + k + 4);
          v k0 = wasm_v128_load32_splat(h0 + k), k1 = wasm_v128_load32_splat(h1 + k),
            k2 = wasm_v128_load32_splat(h2 + k), k3 = wasm_v128_load32_splat(h3 + k);
          a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(k0, x0)); c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(k0, y0));
          a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(k1, x0)); c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(k1, y0));
          a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(k2, x0)); c2 = wasm_f32x4_add(c2, wasm_f32x4_mul(k2, y0));
          a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(k3, x0)); c3 = wasm_f32x4_add(c3, wasm_f32x4_mul(k3, y0));
        }
        f32 *o = buf + f * tw + j;
        wasm_v128_store(o, wasm_f32x4_abs(a0)); wasm_v128_store(o + 4, wasm_f32x4_abs(c0));
        wasm_v128_store(o + tw, wasm_f32x4_abs(a1)); wasm_v128_store(o + tw + 4, wasm_f32x4_abs(c1));
        wasm_v128_store(o + 2 * tw, wasm_f32x4_abs(a2)); wasm_v128_store(o + 2 * tw + 4, wasm_f32x4_abs(c2));
        wasm_v128_store(o + 3 * tw, wasm_f32x4_abs(a3)); wasm_v128_store(o + 3 * tw + 4, wasm_f32x4_abs(c3));
      }
    }
    for (int r = 0; r < 23; r++)
      for (int q = q0; q < q1; q++) {
        f32 mx = 0.f;
        for (int a = 0; a < 3; a++) {
          const f32 *row = buf + (r * 3 + a) * tw + (q - q0) * 3;
          for (int b = 0; b < 3; b++) if (row[b] > mx) mx = row[b];
        }
        out[r * W + q] = selu(mx * bnS + bnB);
      }
  }
  reset(m);
}

// ---------------------------------------------------------------- 잔차 블록 (원본 코드 그대로: bn1은 계산되지만 conv1 입력에는 쓰이지 않음)
// identity(=x 또는 1×3 합성곱) + conv2(selu(bn2(conv1(x)))) → (1,3) 최대풀링
#define PT 32
__attribute__((export_name("block")))
void block(const f32 *img, int Cin, int H, int W,
           const f32 *w1, const f32 *b1, const f32 *s2, const f32 *bb2,
           const f32 *w2, const f32 *b2, const f32 *wd, const f32 *bd,
           int Cout, f32 *out) {
  int Wp = W / 3;
  int tw = PT * 3;
  int TWa = pad8(tw + 2) + 8, TWin = TWa + 8, TWb = pad8(tw);
  unsigned long m = mark();
  f32 *Tin = alloc(Cin * (H + 2) * TWin);
  f32 *A = alloc(Cout * (H + 1) * TWa);
  f32 *B = alloc(Cout * H * TWb);
  f32 *D = wd ? alloc(Cout * H * TWb) : 0;
  int inCh = (H + 2) * TWin, aCh = (H + 1) * TWa, bCh = H * TWb;
  for (int p0 = 0; p0 < Wp; p0 += PT) {
    int p1 = p0 + PT < Wp ? p0 + PT : Wp, c0 = p0 * 3;
    // 입력 타일: 행 위아래 0 한 줄, 열 c0-2 부터
    zero(Tin, Cin * inCh);
    for (int ci = 0; ci < Cin; ci++)
      for (int r = 0; r < H; r++) {
        f32 *dst = Tin + ci * inCh + (r + 1) * TWin;
        const f32 *src = img + (ci * H + r) * W;
        for (int j = 0; j < TWin; j++) { int c = c0 - 2 + j; if (c >= 0 && c < W) dst[j] = src[c]; }
      }
    // conv1 (2×3, 패딩 1,1) → 행 H+1, 열 c0-1 부터
    conv(Tin, Cin, inCh, TWin, 2, w1, b1, Cout, A, aCh, TWa, H + 1, pad8(tw + 2));
    for (int co = 0; co < Cout; co++) {
      f32 s = s2[co], b = bb2[co];
      for (int r = 0; r <= H; r++) {
        f32 *row = A + co * aCh + r * TWa;
        for (int j = 0; j < TWa; j++) {
          int c = c0 - 1 + j;
          row[j] = (c >= 0 && c < W && j < tw + 2) ? selu(row[j] * s + b) : 0.f;
        }
      }
    }
    // conv2 (2×3, 패딩 0,1)
    conv(A, Cout, aCh, TWa, 2, w2, b2, Cout, B, bCh, TWb, H, TWb);
    if (D) conv(Tin + TWin + 1, Cin, inCh, TWin, 1, wd, bd, Cout, D, bCh, TWb, H, TWb);
    for (int co = 0; co < Cout; co++)
      for (int r = 0; r < H; r++) {
        const f32 *bb = B + co * bCh + r * TWb;
        const f32 *dd = D ? D + co * bCh + r * TWb : Tin + co * inCh + (r + 1) * TWin + 2;
        f32 *o = out + (co * H + r) * Wp;
        for (int q = p0; q < p1; q++) {
          int j = (q - p0) * 3;
          f32 m0 = bb[j] + dd[j], m1 = bb[j + 1] + dd[j + 1], m2 = bb[j + 2] + dd[j + 2];
          f32 mx = m0 > m1 ? m0 : m1; o[q] = mx > m2 ? mx : m2;
        }
      }
  }
  reset(m);
}
