#ifndef NEURALNET_METALDEVICES_H_
#define NEURALNET_METALDEVICES_H_

#include <algorithm>
#include <vector>

// Backend mode constants for multiplexer architecture.
// When used as gpuIdx, these select a specific backend for that server thread.
// Default gpuIdx=-1 maps to 0 (GPU-only) in createComputeHandle.
static constexpr int METAL_MUX_GPU = 0;    // MPSGraph-only (GPU) - default
static constexpr int METAL_MUX_ANE = 100;  // CoreML-only (CPU+ANE)

inline bool isSupportedMetalDevice(int idx) {
  return idx == METAL_MUX_GPU || idx == METAL_MUX_ANE;
}

inline bool metalUsesOnlyCoreML(const std::vector<int>& gpuIdxs) {
  return !gpuIdxs.empty() && std::all_of(gpuIdxs.begin(), gpuIdxs.end(), [](int idx) { return idx == METAL_MUX_ANE; });
}

#endif
