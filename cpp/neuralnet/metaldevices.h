#ifndef NEURALNET_METALDEVICES_H_
#define NEURALNET_METALDEVICES_H_

#include <algorithm>
#include <vector>

#include "../neuralnet/nninterface.h"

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

// The batch policy for an evaluator whose server threads use these devices, given backendPolicy from
// NeuralNet::getBatchPolicy, which sees only the config. Core ML evaluates one row at a time, so on Metal an
// evaluator that uses only Core ML keeps dynamic batches even when metalPadBatch pads GPU batches. Other
// backends give device 100 no such meaning, so their policy stands.
inline NeuralNet::BatchPolicy metalBatchPolicyForDevices(
  NeuralNet::BatchPolicy backendPolicy, const std::vector<int>& gpuIdxByServerThread
) {
#ifdef USE_METAL_BACKEND
  if(metalUsesOnlyCoreML(gpuIdxByServerThread))
    return NeuralNet::BatchPolicy::Dynamic;
#else
  (void)gpuIdxByServerThread;
#endif
  return backendPolicy;
}

#endif
