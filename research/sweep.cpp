#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
using namespace std;
// Internal kernel for 54 features, 10 classes and at most 128 byte codes.
// Each sweep resamples one byte at a time from a quadratic loss approximation.
extern "C" void sweep(int seed, int n, int m, int k, int *start, float *C,
                      float *G, float *H, float temp, int sweeps, float decay,
                      float noisy, int *out, float *energy) {
  // H layout [d,10,d,10]
  mt19937 rng(seed);
  uniform_real_distribution<float> urn(0, 1);
  vector<float> g(n * 10), phi(n * m), tmp(m);
  vector<int> order(n);
  for (int j = 0; j < n; j++) {
    order[j] = j;
    for (int w = 0; w < m; w++) {
      float q = 0;
      for (int b = 0; b < 10; b++) {
        float v = 0;
        for (int c = 0; c < 10; c++)
          v += H[(j * 10 + b) * n * 10 + j * 10 + c] * C[w * 10 + c];
        q += C[w * 10 + b] * v;
      }
      phi[j * m + w] = q * .5f;
    }
  }
  auto change = [&](int j, int old, int ix) {
    auto r = H + j * 10 * n * 10;
    float v[10];
    for (int b = 0; b < 10; b++)
      v[b] = C[ix * 10 + b] - C[old * 10 + b];
    for (int l = 0; l < n * 10; l++) {
      float val = 0;
      for (int b = 0; b < 10; b++)
        val += v[b] * r[b * n * 10 + l];
      g[l] += val;
    }
  };
  for (int trial = 0; trial < k; trial++) {
    int *a = out + n * trial;
    copy(start, start + n, a);
    copy(G, G + n * 10, g.begin());
    float T = temp * powf(2, noisy * (2 * urn(rng) - 1)), E = 0;
    for (int it = 0; it < sweeps; it++, T *= decay) {
      shuffle(order.begin(), order.end(), rng);
      for (int j : order) {
        int old = a[j], chosen = old;
        float base[10], best = 1e20;
        for (int b = 0; b < 10; b++) {
          float v = g[j * 10 + b];
          for (int c = 0; c < 10; c++)
            v -= H[(j * 10 + b) * n * 10 + j * 10 + c] * C[old * 10 + c];
          base[b] = v;
        }
        for (int w = 0; w < m; w++) {
          float u = phi[j * m + w];
          for (int b = 0; b < 10; b++)
            u += base[b] * C[w * 10 + b];
          tmp[w] = u;
          if (u < best) {
            best = u;
            chosen = w;
          }
        }
        if (T > 1.e-9) {
          float sum = 0;
          float S[256];
          for (int w = 0; w < m; w++) {
            float e = (best - tmp[w]) / T;
            sum += e > -18 ? expf(e) : 0;
            S[w] = sum;
          }
          float r = urn(rng) * sum;
          for (int w = 0; w < m; w++)
            if (S[w] > r) {
              chosen = w;
              break;
            }
        }
        if (chosen != old) {
          E += tmp[chosen] - tmp[old];
          change(j, old, chosen);
          a[j] = chosen;
        }
      }
    }
    energy[trial] = E;
  }
}
