// Standalone GPU regression for the tensor-core attention kernel. Build for sm_75 or newer.
#include "../neuralnet/cudaflashmma.cuh"
#include <cstdio>
#include <cstdlib>

static void checkCuda(cudaError_t status) {
  if(status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

enum class Case { LargeValues, LargeScores, OneLargeRow };

static bool runCase(Case test, int dim, bool fp16QK) {
  constexpr int rows = 64;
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
    else {
      // Two raw scores overflow in just one query row. After scaling and softmax
      // only key 0 has appreciable weight in that row. Other rows weight all keys equally.
      q[offset] = __float2half(row == 7 ? 300.0f : 0.0f);
      k[offset] = __float2half(row == 0 ? 300.0f : row == 1 ? 299.0f : 0.0f);
      v[offset] = __float2half(row == 0 ? 3.0f : 0.0f);
    }
  }

  bool ok = launchFlashAttentionMma(q, k, v, nullptr, out, 1, rows, 1, 1, dim, dim,
                                    dim, dim, fp16QK, nullptr);
  checkCuda(cudaGetLastError());
  checkCuda(cudaDeviceSynchronize());
  for(int i = 0; ok && i < size; i++) {
    float expected = 0.0f;
    if(i % dim == 0) {
      if(test == Case::LargeValues) expected = 2048.0f;
      else if(test == Case::LargeScores) expected = 1.0f;
      else expected = i / dim == 7 ? 3.0f : 3.0f / rows;
    }
    const float actual = __half2float(out[i]);
    if(actual != expected) {
      std::fprintf(stderr, "case %d, dim %d, fp16QK %d, index %d: expected %g, got %g\n",
                   static_cast<int>(test), dim, fp16QK, i, expected, actual);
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
    for(int mode = 0; mode < 2; mode++) {
      ok &= runCase(Case::LargeValues, dim, mode != 0);
      ok &= runCase(Case::LargeScores, dim, mode != 0);
      ok &= runCase(Case::OneLargeRow, dim, mode != 0);
    }
  }
  if(ok)
    std::puts("Attention accumulation range tests passed.");
  return ok ? 0 : 1;
}
