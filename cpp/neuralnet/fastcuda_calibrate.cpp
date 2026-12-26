#include "../neuralnet/fastcuda_calibrate.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>

namespace fc {
namespace {

using Blocks = std::vector<std::pair<int,unique_ptr_void>>;

struct Pair {
  const TransformerAttentionDesc* attn;
  const TransformerFFNDesc* ffn;
  int paddedFfn; // 0 if the INT8 kernels cannot run this pair
};

void collectPairs(const Blocks& blocks, std::vector<Pair>& pairs) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND)
      collectPairs(static_cast<const NestedBottleneckResidualBlockDesc*>(blocks[i].second.get())->blocks,pairs);
    else if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND && i + 1 < blocks.size() &&
            blocks[i+1].first == TRANSFORMER_FFN_BLOCK_KIND) {
      const auto* attn = static_cast<const TransformerAttentionDesc*>(blocks[i].second.get());
      const auto* ffn = static_cast<const TransformerFFNDesc*>(blocks[i+1].second.get());
      pairs.push_back({attn,ffn,matchesPair(*attn,*ffn) ? stackFfnWidth(ffn->numChannels,ffn->ffnChannels) : 0});
      i++;
    }
  }
}

// Returns the upper triangular U with unit diagonal such that U^T D U is the inverse of H for some
// diagonal D. H is damped as needed to be positive definite.
std::vector<float> inverseFactor(const std::vector<float>& H, int n) {
  const size_t N = n;
  double meanDiag = 0.0;
  for(size_t i = 0; i < N; i++)
    meanDiag += H[i*N+i] / (double)n;
  if(!(meanDiag > 0.0) || !std::isfinite(meanDiag))
    throw StringError("FastCUDA calibration: bad input statistics");

  // With the row and column order reversed, H = R^T R for an upper triangular R, and U is the inverse
  // of R^T in the original order. The loops run along rows so that compilers can vectorize them.
  std::vector<double> R(N*N);
  for(double damping = experiments().gptqDamping; ; damping *= 3.0) {
    for(size_t i = 0; i < N; i++)
      for(size_t j = i; j < N; j++)
        R[i*N+j] = H[(N-1-i)*N+(N-1-j)] + (i == j ? damping * meanDiag : 0.0);
    bool positive = true;
    for(size_t k = 0; k < N && positive; k++) {
      double* rowK = &R[k*N];
      positive = rowK[k] > 0.0;
      if(!positive)
        break;
      const double inv = 1.0 / std::sqrt(rowK[k]);
      for(size_t j = k; j < N; j++)
        rowK[j] *= inv;
      for(size_t i = k+1; i < N; i++) {
        double* rowI = &R[i*N];
        const double c = rowK[i];
        for(size_t j = i; j < N; j++)
          rowI[j] -= c * rowK[j];
      }
    }
    if(positive)
      break;
    if(damping > 1e6)
      throw StringError("FastCUDA calibration: could not factor the input statistics");
  }

  std::vector<double> inverse(N*N,0.0);
  for(size_t i = 0; i < N; i++) {
    double* rowI = &inverse[i*N];
    for(size_t k = 0; k < i; k++) {
      const double c = R[k*N+i];
      const double* rowK = &inverse[k*N];
      for(size_t j = 0; j <= k; j++)
        rowI[j] -= c * rowK[j];
    }
    const double inv = 1.0 / R[i*N+i];
    rowI[i] = 1.0;
    for(size_t j = 0; j <= i; j++)
      rowI[j] *= inv;
  }

  std::vector<float> U(N*N,0.0f);
  for(size_t i = 0; i < N; i++) {
    const double* src = &inverse[(N-1-i)*N];
    const double inv = 1.0 / src[N-1-i];
    for(size_t j = i; j < N; j++)
      U[i*N+j] = (float)(src[N-1-j] * inv);
  }
  return U;
}

// Rounds each row of w [rows][n] to multiples of its largest magnitude / 127, the scale that the
// weight upload derives again from the rounded row. After each weight is rounded, the weights that
// are not rounded yet are adjusted to compensate for its error on inputs with second moments H.
void roundRows(std::vector<float>& w, int n, const std::vector<float>& H) {
  testAssert(H.size() == (size_t)n * n && w.size() % n == 0);
  // Without any nonzero input there is no error to compensate for, and the upload rounds the row by itself.
  if(std::all_of(H.begin(),H.end(),[](float h) { return h == 0.0f; }))
    return;
  // The errors of the weights that are rounded last are compensated least. If requested, those are the weights with the
  // smallest inputs.
  std::vector<int> order(n);
  std::iota(order.begin(),order.end(),0);
  const bool permute = experiments().gptqOrder;
  std::vector<float> permutedH;
  std::vector<float> permutedRow(n);
  if(permute) {
    std::stable_sort(order.begin(),order.end(),[&](int a, int b) { return H[(size_t)a*n+a] > H[(size_t)b*n+b]; });
    permutedH.resize(H.size());
    for(int i = 0; i < n; i++)
      for(int j = 0; j < n; j++)
        permutedH[(size_t)i*n+j] = H[(size_t)order[i]*n+order[j]];
  }
  const std::vector<float> U = inverseFactor(permute ? permutedH : H,n);
  for(size_t start = 0; start < w.size(); start += n) {
    float* original = &w[start];
    float* row = original;
    if(permute) {
      row = permutedRow.data();
      for(int i = 0; i < n; i++)
        row[i] = original[order[i]];
    }
    int largest = 0;
    for(int i = 1; i < n; i++)
      if(std::fabs(row[i]) > std::fabs(row[largest]))
        largest = i;
    const float maxAbs = std::fabs(row[largest]);
    // Padding rows
    if(maxAbs <= 0.0f)
      continue;
    const float scale = maxAbs / 127.0f;
    // The largest weight keeps its value, so that the upload finds the same scale.
    const float largestValue = row[largest];
    for(int i = 0; i < n; i++) {
      const float rounded = i == largest ? largestValue :
        std::max(-127.0f,std::min(127.0f,std::nearbyint(row[i] / scale))) * scale;
      const float error = row[i] - rounded;
      row[i] = rounded;
      const float* u = &U[(size_t)i*n];
      for(int j = i+1; j < n; j++)
        row[j] -= error * u[j];
    }
    if(permute) {
      for(int i = 0; i < n; i++)
        original[order[i]] = row[i];
    }
  }
}

// Second moments of x' for x' = the rotated x, see rotateRows.
void rotateMoments(std::vector<float>& H, int n, int blockSize) {
  for(int pass = 0; pass < 2; pass++) {
    rotateRows(H,n,blockSize);
    for(int i = 0; i < n; i++)
      for(int j = 0; j < i; j++)
        std::swap(H[(size_t)i*n+j],H[(size_t)j*n+i]);
  }
}

// Factors for the n inputs of the matrix w [rows][n] that minimize the product of the total second moment of the scaled
// inputs and the squared norm of the inversely scaled matrix, which the errors of the quantized inputs are proportional
// to once a rotation has spread the inputs evenly. strength is an exponent from 0 (no scaling) to 1. H has the second
// moments of the inputs.
std::vector<float> balanceFactors(const std::vector<float>& w, int n, const std::vector<float>& H, double strength) {
  const double maxFactor = 8.0;
  std::vector<double> logs(n,0.0);
  double logSum = 0.0;
  int count = 0;
  for(int i = 0; i < n; i++) {
    double weightSum = 0.0;
    for(size_t row = 0; row < w.size(); row += n)
      weightSum += (double)w[row+i] * w[row+i];
    const double moment = H[(size_t)i*n+i];
    if(weightSum > 0.0 && moment > 0.0) {
      logs[i] = 0.25 * strength * (std::log(weightSum) - std::log(moment));
      logSum += logs[i];
      count++;
    }
  }
  std::vector<float> factors(n,1.0f);
  for(int i = 0; i < n; i++) {
    if(H[(size_t)i*n+i] > 0.0f && logs[i] != 0.0)
      factors[i] = (float)std::min(maxFactor,std::max(1.0 / maxFactor,std::exp(logs[i] - logSum / count)));
  }
  return factors;
}

void scaleMoments(std::vector<float>& H, const std::vector<float>& factors) {
  const size_t n = factors.size();
  for(size_t i = 0; i < n; i++)
    for(size_t j = 0; j < n; j++)
      H[i*n+j] *= factors[i] * factors[j];
}

void divideColumns(std::vector<float>& w, const std::vector<float>& factors) {
  const size_t n = factors.size();
  for(size_t row = 0; row < w.size(); row += n)
    for(size_t i = 0; i < n; i++)
      w[row+i] /= factors[i];
}

using Matrix32 = std::array<std::array<double,32>,32>;

Matrix32 multiply(const Matrix32& a, const Matrix32& b) {
  Matrix32 r{};
  for(int i = 0; i < 32; i++)
    for(int k = 0; k < 32; k++)
      for(int j = 0; j < 32; j++)
        r[i][j] += a[i][k] * b[k][j];
  return r;
}

Matrix32 transpose(const Matrix32& a) {
  Matrix32 r;
  for(int i = 0; i < 32; i++)
    for(int j = 0; j < 32; j++)
      r[i][j] = a[j][i];
  return r;
}

// The lower triangular L with L L^T = a, where a gets a small multiple of the identity added.
Matrix32 choleskyDamped(const Matrix32& a, double damping) {
  double mean = 0.0;
  for(int i = 0; i < 32; i++)
    mean += a[i][i] / 32.0;
  Matrix32 L{};
  for(int i = 0; i < 32; i++) {
    for(int j = 0; j <= i; j++) {
      double sum = a[i][j] + (i == j ? damping * mean : 0.0);
      for(int k = 0; k < j; k++)
        sum -= L[i][k] * L[j][k];
      if(i == j) {
        if(!(sum > 0.0))
          throw StringError("FastCUDA calibration: could not factor the statistics of a head");
        L[i][i] = std::sqrt(sum);
      }
      else
        L[i][j] = sum / L[j][j];
    }
  }
  return L;
}

// Jacobi's method. Returns the eigenvectors in the columns and leaves the eigenvalues on the diagonal of a.
Matrix32 eigenvectors(Matrix32& a) {
  Matrix32 v{};
  for(int i = 0; i < 32; i++)
    v[i][i] = 1.0;
  for(int sweep = 0; sweep < 30; sweep++) {
    double off = 0.0;
    double diag = 0.0;
    for(int i = 0; i < 32; i++) {
      diag += a[i][i] * a[i][i];
      for(int j = 0; j < i; j++)
        off += a[i][j] * a[i][j];
    }
    if(off <= 1e-24 * diag)
      break;
    for(int p = 0; p < 32; p++) {
      for(int q = p+1; q < 32; q++) {
        if(a[p][q] == 0.0)
          continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for(int k = 0; k < 32; k++) {
          const double x = a[k][p];
          const double y = a[k][q];
          a[k][p] = c * x - s * y;
          a[k][q] = s * x + c * y;
        }
        for(int k = 0; k < 32; k++) {
          const double x = a[p][k];
          const double y = a[q][k];
          a[p][k] = c * x - s * y;
          a[q][k] = s * x + c * y;
        }
        for(int k = 0; k < 32; k++) {
          const double x = v[k][p];
          const double y = v[k][q];
          v[k][p] = c * x - s * y;
          v[k][q] = s * x + c * y;
        }
      }
    }
  }
  return v;
}

// Replaces the values V of each head by V T and the head's part of the output projection to match, for an invertible T.
// Attention is linear in V, so this changes nothing but the errors of the INT8 attention output, which has one scale
// for the 32 channels of a head. H has the second moments of the attention output and is changed in the same way.
void transformValues(HostPair& layer, int C, std::vector<float>& H, bool balanced) {
  Matrix32 hadamard;
  for(int i = 0; i < 32; i++) {
    for(int j = 0; j < 32; j++) {
      int bits = 0;
      for(int k = i & j; k != 0; k >>= 1)
        bits += k & 1;
      hadamard[i][j] = (bits % 2 ? -1.0 : 1.0) * std::sqrt(1.0 / 32.0);
    }
  }
  const size_t N = C;
  for(size_t h = 0; h < N; h += 32) {
    Matrix32 T = hadamard;
    Matrix32 inverse = transpose(hadamard);
    Matrix32 sigma;
    for(int i = 0; i < 32; i++)
      for(int j = 0; j < 32; j++)
        sigma[i][j] = H[(h+i)*N+(h+j)];
    double trace = 0.0;
    for(int i = 0; i < 32; i++)
      trace += sigma[i][i];
    if(balanced && trace > 0.0) {
      // With sigma = L L^T and L^T G L = U S^2 U^T, where G has the second moments of the output projection,
      // B = L^-T U S^1/2 makes both second moments equal to S. That is the minimum of the product of their traces.
      Matrix32 G{};
      for(size_t row = 0; row < N; row++)
        for(int i = 0; i < 32; i++)
          for(int j = 0; j < 32; j++)
            G[i][j] += (double)layer.wOut[row*N+h+i] * layer.wOut[row*N+h+j];
      const Matrix32 L = choleskyDamped(sigma,0.001);
      Matrix32 M = multiply(transpose(L),multiply(G,L));
      const Matrix32 U = eigenvectors(M);
      double largest = 0.0;
      for(int i = 0; i < 32; i++)
        largest = std::max(largest,M[i][i]);
      if(largest > 0.0) {
        // Back substitution for L^T X = U.
        Matrix32 X{};
        for(int j = 0; j < 32; j++) {
          for(int i = 31; i >= 0; i--) {
            double sum = U[i][j];
            for(int k = i+1; k < 32; k++)
              sum -= L[k][i] * X[k][j];
            X[i][j] = sum / L[i][i];
          }
        }
        Matrix32 B = X;
        Matrix32 inverseB = multiply(transpose(U),transpose(L));
        double newTrace = 0.0;
        std::array<double,32> root;
        for(int i = 0; i < 32; i++) {
          root[i] = std::pow(std::max(M[i][i],1e-6 * largest),0.25);
          newTrace += root[i] * root[i];
        }
        // Keep the total size of the values, so that FP16 is as safe as before.
        const double keep = std::sqrt(trace / newTrace);
        for(int i = 0; i < 32; i++) {
          for(int j = 0; j < 32; j++) {
            B[i][j] *= root[j] * keep;
            inverseB[j][i] /= root[j] * keep;
          }
        }
        T = multiply(B,hadamard);
        inverse = multiply(transpose(hadamard),inverseB);
      }
    }

    // V is x wV^T, so that wV' = T^T wV, and wOut' = wOut T^-T.
    std::array<double,32> tmp;
    for(size_t c = 0; c < N; c++) {
      float* v = &layer.wQkv[(2*N+h)*N+c];
      for(int j = 0; j < 32; j++) {
        tmp[j] = 0.0;
        for(int i = 0; i < 32; i++)
          tmp[j] += T[i][j] * v[i*N];
      }
      for(int j = 0; j < 32; j++)
        v[j*N] = (float)tmp[j];
    }
    for(size_t row = 0; row < N; row++) {
      float* o = &layer.wOut[row*N+h];
      for(int j = 0; j < 32; j++) {
        tmp[j] = 0.0;
        for(int i = 0; i < 32; i++)
          tmp[j] += inverse[j][i] * o[i];
      }
      for(int j = 0; j < 32; j++)
        o[j] = (float)tmp[j];
    }
    for(size_t other = 0; other < N; other++) {
      for(int j = 0; j < 32; j++) {
        tmp[j] = 0.0;
        for(int i = 0; i < 32; i++)
          tmp[j] += T[i][j] * H[other*N+h+i];
      }
      for(int j = 0; j < 32; j++)
        H[other*N+h+j] = (float)tmp[j];
    }
    for(size_t other = 0; other < N; other++) {
      for(int j = 0; j < 32; j++) {
        tmp[j] = 0.0;
        for(int i = 0; i < 32; i++)
          tmp[j] += T[i][j] * H[(h+i)*N+other];
      }
      for(int j = 0; j < 32; j++)
        H[(h+j)*N+other] = (float)tmp[j];
    }
  }
}

HostPair solvePair(const Pair& pair, const ProjectionMoments& moments) {
  const int C = pair.ffn->numChannels;
  const int F = pair.paddedFfn;
  const Experiments& exp = experiments();
  HostPair layer = packPairUnrotated(*pair.attn,*pair.ffn,F);
  std::vector<float> attnIn = moments.in.at(pair.attn->name);
  std::vector<float> ffnIn = moments.in.at(pair.ffn->name);
  const std::vector<float>& ffnOut = moments.out.at(pair.ffn->name);
  const int unpaddedF = pair.ffn->ffnChannels;
  testAssert(ffnOut.size() == (size_t)unpaddedF * unpaddedF);
  std::vector<float> paddedOut((size_t)F * F,0.0f);
  for(int i = 0; i < unpaddedF; i++)
    std::copy_n(&ffnOut[(size_t)i*unpaddedF],unpaddedF,&paddedOut[(size_t)i*F]);

  if(exp.balanceFfn > 0.0) {
    // The gate multiplies the output of SwiGLU, so it can scale each of its channels.
    const std::vector<float> factors = balanceFactors(layer.wDown,F,paddedOut,exp.balanceFfn);
    divideColumns(layer.wDown,factors);
    scaleMoments(paddedOut,factors);
    for(int f = 0; f < F; f++)
      for(int c = 0; c < C; c++)
        layer.wUg[(size_t)(F + f) * C + c] *= factors[f];
  }
  if(exp.balanceIn > 0.0) {
    auto balance = [&](std::vector<float>& w, std::vector<float>& gamma, std::vector<float>& H) {
      const std::vector<float> factors = balanceFactors(w,C,H,exp.balanceIn);
      divideColumns(w,factors);
      scaleMoments(H,factors);
      for(int c = 0; c < C; c++)
        gamma[c] *= factors[c];
    };
    balance(layer.wQkv,layer.norm1.gamma,attnIn);
    balance(layer.wUg,layer.norm2.gamma,ffnIn);
  }
  rotatePair(layer);
  const std::vector<float> balance = balanceValues(layer,C);

  if(usesHadamard(C)) {
    rotateMoments(attnIn,C,normRotationSize(C,F));
    rotateMoments(ffnIn,C,normRotationSize(C,F));
  }
  std::vector<float> attnOut = moments.out.at(pair.attn->name);
  for(int i = 0; i < C; i++)
    for(int j = 0; j < C; j++)
      attnOut[(size_t)i*C+j] *= balance[i] * balance[j];
  if(exp.valueRotation != 0)
    transformValues(layer,C,attnOut,exp.valueRotation == 2);
  if(usesHadamard(C))
    rotateMoments(paddedOut,F,ffnRotationSize(C,F));

  roundRows(layer.wQkv,C,attnIn);
  roundRows(layer.wOut,C,attnOut);
  roundRows(layer.wUg,C,ffnIn);
  roundRows(layer.wDown,F,paddedOut);
  return layer;
}

double sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

} // namespace

bool canCalibrate(const ModelDesc& desc) {
  std::vector<Pair> pairs;
  collectPairs(desc.trunk.blocks,pairs);
  return std::any_of(pairs.begin(),pairs.end(),[](const Pair& pair) { return pair.paddedFfn != 0; });
}

std::shared_ptr<Calibration> solveRounding(const ModelDesc& desc, const ProjectionMoments& moments, int numThreads) {
  std::vector<Pair> pairs;
  collectPairs(desc.trunk.blocks,pairs);
  auto result = std::make_shared<Calibration>();
  std::vector<std::optional<HostPair>> layers(pairs.size());
  std::atomic<size_t> next(0);
  std::mutex errorMutex;
  std::exception_ptr error;
  auto work = [&]() {
    try {
      for(size_t i; (i = next++) < pairs.size(); )
        if(pairs[i].paddedFfn)
          layers[i] = solvePair(pairs[i],moments);
    }
    catch(...) {
      std::lock_guard<std::mutex> lock(errorMutex);
      error = std::current_exception();
    }
  };
  std::vector<std::thread> threads;
  for(int t = 1; t < numThreads; t++)
    threads.emplace_back(work);
  work();
  for(auto& thread : threads)
    thread.join();
  if(error)
    std::rethrow_exception(error);
  for(size_t i = 0; i < pairs.size(); i++)
    if(layers[i])
      result->layers.emplace(pairs[i].attn,std::move(*layers[i]));
  return result;
}

// Each offset is the mean error weighted by the derivative of the postprocessed output with respect
// to the raw one, so that it cancels the mean error of the postprocessed output to first order.
OutputOffsets fitOffsets(
  const ModelPostProcessParams& params, const std::vector<RawOutputs>& reference, const std::vector<RawOutputs>& quantized
) {
  testAssert(reference.size() == quantized.size() && reference.size() > 0);
  const double mult = params.outputScaleMultiplier;
  // With a slope, the error is modeled as offset + slope * the quantized output, by weighted least squares.
  auto fit = [&](auto&& value, auto&& weight, float* slope = nullptr) {
    double sum = 0.0, weightSum = 0.0;
    for(size_t i = 0; i < reference.size(); i++) {
      const double w = weight(reference[i]);
      sum += w * ((double)value(quantized[i]) - (double)value(reference[i]));
      weightSum += w;
    }
    double offset = sum / weightSum;
    if(slope != nullptr && experiments().offsetSlope) {
      double mean = 0.0;
      for(size_t i = 0; i < reference.size(); i++)
        mean += weight(reference[i]) * (double)value(quantized[i]) / weightSum;
      double covariance = 0.0, variance = 0.0;
      for(size_t i = 0; i < reference.size(); i++) {
        const double w = weight(reference[i]);
        const double x = (double)value(quantized[i]) - mean;
        covariance += w * x * ((double)value(quantized[i]) - (double)value(reference[i]));
        variance += w * x * x;
      }
      const double fitted = variance > 0.0 ? covariance / variance : 0.0;
      if(!std::isfinite(fitted))
        throw StringError("FastCUDA calibration: non-finite outputs");
      *slope = (float)fitted;
      offset -= fitted * mean;
    }
    if(!std::isfinite(offset))
      throw StringError("FastCUDA calibration: non-finite outputs");
    return (float)offset;
  };
  auto one = [](const RawOutputs&) { return 1.0; };

  OutputOffsets offsets;
  offsets.winMinusLoss = fit(
    [](const RawOutputs& o) { return o.win - o.loss; },
    [&](const RawOutputs& o) {
      const double top = std::max(o.win,std::max(o.loss,o.noResult));
      const double win = std::exp((o.win - top) * mult);
      const double loss = std::exp((o.loss - top) * mult);
      const double total = win + loss + std::exp((o.noResult - top) * mult);
      return win * loss / (total * total);
    },
    &offsets.winMinusLossSlope);
  offsets.scoreMean = fit([](const RawOutputs& o) { return o.scoreMean; },one,&offsets.scoreMeanSlope);
  offsets.lead = fit([](const RawOutputs& o) { return o.lead; },one,&offsets.leadSlope);
  offsets.scoreStdev = fit(
    [](const RawOutputs& o) { return o.scoreStdev; },
    [&](const RawOutputs& o) { return sigmoid(o.scoreStdev * mult); });
  offsets.varTimeLeft = fit(
    [](const RawOutputs& o) { return o.varTimeLeft; },
    [&](const RawOutputs& o) { return sigmoid(o.varTimeLeft * mult); });
  offsets.shorttermWinlossError = fit(
    [](const RawOutputs& o) { return o.shorttermWinlossError; },
    [&](const RawOutputs& o) { return sigmoid(o.shorttermWinlossError * mult * 0.5); });
  offsets.shorttermScoreError = fit(
    [](const RawOutputs& o) { return o.shorttermScoreError; },
    [&](const RawOutputs& o) { return sigmoid(o.shorttermScoreError * mult * 0.5); });
  return offsets;
}

RawOutputs getRawOutputs(const NNOutput& o) {
  return {
    o.whiteWinProb, o.whiteLossProb, o.whiteNoResultProb,
    o.whiteScoreMean, o.whiteScoreMeanSq, o.whiteLead, o.varTimeLeft,
    o.shorttermWinlossError, o.shorttermScoreError
  };
}

void subtractOffsets(const OutputOffsets& offsets, NNOutput& o) {
  const float winMinusLoss = offsets.winMinusLoss + offsets.winMinusLossSlope * (o.whiteWinProb - o.whiteLossProb);
  o.whiteWinProb -= 0.5f * winMinusLoss;
  o.whiteLossProb += 0.5f * winMinusLoss;
  o.whiteScoreMean -= offsets.scoreMean + offsets.scoreMeanSlope * o.whiteScoreMean;
  o.whiteScoreMeanSq -= offsets.scoreStdev;
  o.whiteLead -= offsets.lead + offsets.leadSlope * o.whiteLead;
  o.varTimeLeft -= offsets.varTimeLeft;
  o.shorttermWinlossError -= offsets.shorttermWinlossError;
  o.shorttermScoreError -= offsets.shorttermScoreError;
}

} // namespace fc
