// A binary move updates the whole gradient in O(bits) on this local quadratic.
// Each local run holds the first bit fixed. Initialization and crossover can change it.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

extern "C" void quench(int d, int runs, int steps, int seed, const float *start,
                       const float *g, const float *H, const float *tmax,
                       float cool, float *result, float *value) {
    std::mt19937 rng(seed);
    std::vector<float> grad(d), state(d);
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    for (int r = 0; r < runs; r++) {
        float *dst = result + r * d;
        std::copy(start, start + d, state.begin());
        std::copy(start, start + d, dst);
        std::copy(g, g + d, grad.begin());
        float energy = 0, best = 0, temp = tmax[r];
        for (int k = 0; k < steps; k++, temp *= cool) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int j : order) {
                if (j == 0) continue;
                float y = 1 - 2 * state[j];
                float delta = y * grad[j] + .5f * H[j*d + j];
                if (delta > 0 && (delta >= 14 * temp ||
                    float(rng()) * (1.f / 4294967296.f) > expf(-delta / temp)))
                    continue;
                state[j] += y;
                energy += delta;
                const float *row = H + j*d;
                for (int a = 0; a < d; a++) grad[a] += y * row[a];
                if (energy < best) {
                    best = energy;
                    std::copy(state.begin(), state.end(), dst);
                }
            }
        }
        value[r] = best;
    }
}
