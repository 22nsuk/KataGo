#include "../tests/tests.h"

#include "../neuralnet/metaldevices.h"
#include "../neuralnet/nninterface.h"
#include "../program/gtpconfig.h"
#include "../program/setup.h"

using namespace std;

//Tests of the fork's device and batch policy setup. Kept out of command/runtests.cpp so that file stays upstream's.
void Tests::runKgBackendPolicyTests() {
  //The benchmark picks its batch policy from Setup::getGpuIdxByServerThread before it loads the model, so that must
  //give the devices that initializeNNEvaluator then gives the loaded model.
  {
    Logger logger(nullptr, false, false);
    Rand seedRand("getGpuIdxByServerThread");
    //Two server threads on every backend. onnxProvider is required on ONNX, and marked used elsewhere.
    const map<string,string> baseKvs = {
      {"debugSkipNeuralNet","true"}, {"nnCacheSizePowerOfTwo","10"}, {"nnMutexPoolSizePowerOfTwo","4"},
      {"numNNServerThreadsPerModel","2"}, {"numEigenThreadsPerModel","2"}, {"onnxProvider","cpu"}
    };
    auto devicesOf = [&](const map<string,string>& kvs, size_t modelIdx) {
      map<string,string> all = baseKvs;
      for(const auto& kv: kvs)
        all[kv.first] = kv.second;
      ConfigParser cfg(all);
      const vector<int> devices = Setup::getGpuIdxByServerThread(cfg, modelIdx, 2);
      //It reads a copy of the config, so the keys are still unused for the real load.
      testAssert(cfg.unusedKeys().size() == all.size());
      vector<string> nnModelFiles(modelIdx+1);
      nnModelFiles[modelIdx] = "/dev/null";
      Setup::LoadedNNEvaluators nnEvals = Setup::initializeNNEvaluators(
        nnModelFiles, nnModelFiles, {}, cfg, logger, seedRand, 2, 19, 19,
        Setup::MaxBatchSizeRequest::fromConcurrency(), false, false, Setup::SETUP_FOR_GTP
      );
      testAssert(nnEvals.distinct.size() == 1);
      testAssert(nnEvals.distinct[0]->getGpuIdxByServerThread() == devices);
      delete nnEvals.distinct[0];
      return devices;
    };
    testAssert(devicesOf({}, 0) == vector<int>({-1, -1}));
    testAssert(devicesOf({{"gpuToUse","3"}}, 0) == vector<int>({3, 3}));
    testAssert(devicesOf({{"gpuToUse","3"}, {"deviceToUse","4"}}, 0) == vector<int>({4, 4}));
    testAssert(devicesOf({{"deviceToUse","4"}, {"gpuToUseThread1","5"}}, 0) == vector<int>({4, 5}));
    testAssert(devicesOf({{"deviceToUseThread0","5"}, {"gpuToUseThread1","6"}, {"gpuToUseModel0","7"}}, 0) == vector<int>({7, 7}));
    testAssert(devicesOf({{"gpuToUseModel0","7"}, {"deviceToUseModel0Thread1","8"}}, 0) == vector<int>({7, 8}));
    //Keys for another config index do not apply.
    testAssert(devicesOf({{"gpuToUse","3"}, {"deviceToUseModel1","9"}}, 0) == vector<int>({3, 3}));
    testAssert(devicesOf({{"gpuToUse","3"}, {"deviceToUseModel1","9"}, {"gpuToUseModel0Thread1","8"}}, 1) == vector<int>({9, 9}));
    //Of the keys for each backend, only this backend's applies, and it comes before the keys without a backend.
    {
      map<string,string> kvs = {{"deviceToUse","3"}};
      const vector<string> prefixes = Setup::getBackendPrefixes();
      for(size_t i = 0; i<prefixes.size(); i++)
        kvs[prefixes[i] + "GpuToUse"] = Global::uint64ToString(10+i);
      const vector<int> devices = devicesOf(kvs, 0);
      testAssert(devices.size() == 2 && devices[0] == devices[1]);
      testAssert(devices[0] >= 10 && devices[0] < 10 + (int)prefixes.size());
    }
  }

#ifndef USE_METAL_BACKEND
  //Only Metal gives device 100 a meaning (Core ML), so elsewhere the backend's policy stands.
  testAssert(metalBatchPolicyForDevices(NeuralNet::BatchPolicy::FixedShape, {100, 100}) == NeuralNet::BatchPolicy::FixedShape);
#endif

#ifdef USE_METAL_BACKEND
  {
    using Policy = NeuralNet::BatchPolicy;
    //Initialized, since Setup::getGpuIdxByServerThread copies it.
    ConfigParser cfg(map<string,string>{});
    for(const vector<int>& devices : {vector<int>{100}, vector<int>{0, 100}}) {
      istringstream generated(GTPConfig::makeConfig(Rules(), 32, 32, 1.0, 0.0, devices, 1, -1, 12, 10, 8));
      ConfigParser reloaded(generated);
      testAssert(Setup::getGpuIdxByServerThread(reloaded, 0, 8) == devices);
    }
    auto policy = [&](size_t modelIdx = 0) {
      return metalBatchPolicyForDevices(NeuralNet::getBatchPolicy(cfg), Setup::getGpuIdxByServerThread(cfg, modelIdx, 16));
    };
    testAssert(policy() == Policy::FixedShape);
    cfg.overrideKey("nnMaxBatchSize", "64");
    testAssert(policy() == Policy::Dynamic);
    cfg.overrideKey("metalPadBatch", "true");
    testAssert(policy() == Policy::FixedShape);
    cfg.overrideKey("metalPadBatch", "auto");
    testAssert(policy() == Policy::Dynamic);
    cfg.overrideKey("nnMaxBatchSize", "");
    testAssert(policy() == Policy::FixedShape);
    cfg.overrideKey("metalPadBatch", "false");
    testAssert(policy() == Policy::Dynamic);
    cfg.overrideKey("metalPadBatch", "auto");
    cfg.overrideKey("metalDeviceToUse", "100");
    cfg.overrideKey("metalDeviceToUseModel0Thread1", "0");
    testAssert(policy() == Policy::Dynamic); // Thread 1 is not assigned yet.
    cfg.overrideKey("numNNServerThreadsPerModel", "2");
    testAssert(policy() == Policy::FixedShape); // Mixed 100/0.
    testAssert(policy(1) == Policy::Dynamic); // Both threads inherit 100.
    cfg.overrideKey("nnMaxBatchSize", "64");
    testAssert(policy() == Policy::Dynamic);
    cfg.overrideKey("nnMaxBatchSize", "");
    cfg.overrideKey("metalPadBatch", "true");
    testAssert(policy() == Policy::FixedShape);
    testAssert(policy(1) == Policy::Dynamic);
    cfg.overrideKey("metalPadBatch", "false");
    testAssert(policy() == Policy::Dynamic);
    testAssert(NeuralNet::getNumEffectiveDevices(cfg, {-1, 0}) == 1);
    testAssert(NeuralNet::getNumEffectiveDevices(cfg, {-1, 0, 100}) == 2);
    testAssert(Setup::computeFixedShapeMaxBatchSize(2, 1) == 1);
    testAssert(Setup::computeFixedShapeMaxBatchSize(9, 2) == 3);

    //initializeNNEvaluators sizes its batches by the same policy. For 16 concurrent evaluations, Core ML alone
    //keeps dynamic batches of 16, while a GPU thread makes them fixed-shape, split over the two devices.
    auto maxBatchSizeOf = [&](const map<string,string>& kvs) {
      map<string,string> all = {
        {"debugSkipNeuralNet","true"}, {"nnCacheSizePowerOfTwo","10"}, {"nnMutexPoolSizePowerOfTwo","4"},
        {"numNNServerThreadsPerModel","2"}
      };
      for(const auto& kv: kvs)
        all[kv.first] = kv.second;
      ConfigParser evalCfg(all);
      Logger logger(nullptr, false, false);
      Rand seedRand("metalBatchPolicyForDevices");
      const vector<string> nnModelFiles = {"/dev/null"};
      Setup::LoadedNNEvaluators nnEvals = Setup::initializeNNEvaluators(
        nnModelFiles, nnModelFiles, {}, evalCfg, logger, seedRand, 16, 19, 19,
        Setup::MaxBatchSizeRequest::fromConcurrency(), false, false, Setup::SETUP_FOR_GTP
      );
      testAssert(nnEvals.distinct.size() == 1);
      const int maxBatchSize = nnEvals.distinct[0]->getMaxBatchSize();
      delete nnEvals.distinct[0];
      return maxBatchSize;
    };
    testAssert(maxBatchSizeOf({{"metalDeviceToUse","100"}}) == 16);
    testAssert(maxBatchSizeOf({{"metalDeviceToUse","100"}, {"metalDeviceToUseThread1","0"}}) == 4);
  }
#endif
}
