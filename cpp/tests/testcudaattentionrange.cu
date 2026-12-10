// Standalone GPU regression for the tensor-core attention kernel with FP32 accumulation, this fork's
// default (cudaMmaAttentionFP16Accum=false). Build for sm_75 or newer. FP16 accumulation, upstream's
// default, overflows on the large values and scores here by design (see cudaflashmma.cuh).
#include "../neuralnet/cudaflashmma.cuh"
#include <cstdio>
#include <cstdlib>

static void checkCuda(cudaError_t status) {
  if(status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

enum class Case { LargeValues, LargeScores, OneLargeRow, CancellingScores };

static bool runCase(Case test, int dim) {
  const int rows = test == Case::CancellingScores ? 4 : 64;
  const int size = rows * dim;
  half* data = nullptr;
  checkCuda(cudaMallocManaged(&data, 4 * size * sizeof(half)));
  half* q = data;
  half* k = q + size;
  half* v = k + size;
  half* out = v + size;
  for(int i = 0; i < size; i++) {
    q[i] = k[i] = v[i] = __float2half(0.0f);
    out[i] = __float2half(-1.0f);
  }
  for(int row = 0; row < rows; row++) {
    const int offset = row * dim;
    if(test == Case::LargeValues)
      v[offset] = __float2half(2048.0f);
    else if(test == Case::LargeScores) {
      q[offset] = k[offset] = __float2half(300.0f);
      v[offset] = __float2half(1.0f);
    }
    else if(test == Case::OneLargeRow) {
      // Two raw scores overflow in just one query row. After scaling and softmax
      // only key 0 has appreciable weight in that row. Other rows weight all keys equally.
      q[offset] = __float2half(row == 7 ? 300.0f : 0.0f);
      k[offset] = __float2half(row == 0 ? 300.0f : row == 1 ? 299.0f : 0.0f);
      v[offset] = __float2half(row == 0 ? 3.0f : 0.0f);
    }
    else {
      // Raw scores 16384 + 1 + 1 - 16384 and 16384 + 7 + 7 - 16384.
      if(row % 2 == 0) {
        q[offset] = q[offset + 48] = __float2half(128.0f);
        q[offset + 16] = q[offset + 32] = __float2half(1.0f);
      }
      k[offset] = __float2half(128.0f);
      k[offset + 48] = __float2half(-128.0f);
      k[offset + 16] = k[offset + 32] = __float2half(row % 2 == 0 ? 1.0f : 7.0f);
      v[offset] = __float2half(row % 2 == 0 ? 0.0f : 1.0f);
    }
  }

  bool ok = launchFlashAttentionMma(q, k, v, nullptr, out, 1, rows, 1, 1, dim, dim,
                                    dim, dim, false, nullptr);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  for(int i = 0; ok && i < size; i++) {
    float expected = 0.0f;
    if(i % dim == 0) {
      if(test == Case::LargeValues) expected = 2048.0f;
      else if(test == Case::LargeScores) expected = 1.0f;
      else if(test == Case::CancellingScores) {
        // P(high key) = sigmoid((14 - 2) / sqrt(64)) for a nonzero query.
        expected = (i / dim) % 2 == 0 ? __half2float(__float2half(1.0f / (1.0f + expf(-1.5f)))) : 0.5f;
      }
      else expected = i / dim == 7 ? 3.0f : 3.0f / rows;
    }
    const float actual = __half2float(out[i]);
    if(actual != expected) {
      std::fprintf(stderr, "case %d, dim %d, index %d: expected %g, got %g\n",
                   static_cast<int>(test), dim, i, expected, actual);
      ok = false;
    }
  }
  checkCuda(cudaFree(data));
  return ok;
}

int main() {
  if(!flashAttentionMmaSupportedOnCurrentDevice()) {
    std::fprintf(stderr, "This test requires a tensor-core attention build and GPU (sm_75+).\n");
    return 1;
  }
  bool ok = true;
  for(int dim = 32; dim <= 64; dim *= 2) {
    ok &= runCase(Case::LargeValues, dim);
    ok &= runCase(Case::LargeScores, dim);
    ok &= runCase(Case::OneLargeRow, dim);
  }
  ok &= runCase(Case::CancellingScores, 64);
  if(ok)
    std::puts("Attention accumulation range tests passed.");
  return ok ? 0 : 1;
}
