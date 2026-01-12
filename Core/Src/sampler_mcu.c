// SPDX-License-Identifier: MIT
// Derived from llama2.c by Andrej Karpathy (MIT License).
// Portions/Modifications Copyright (c) 2025 Andreas Schuh.

/*
 * Sampling utilities (ported from Karpathy run.c).
 *
 * Given logits (unnormalized scores over the vocabulary), this module produces
 * the next token id using:
 *  - temperature scaling
 *  - softmax
 *  - argmax (temperature==0)
 *  - multinomial sampling or nucleus (top-p) sampling
 *
 * IMPORTANT: sampler_sample() may modify the logits buffer in-place.
 */

#include "sampler_mcu.h"

#include <math.h>
#include <stdlib.h>

// We use newlib's qsort.
extern void qsort(void* base, unsigned int nmemb, unsigned int size, int (*compar)(const void*, const void*));

static void softmax(float* x, int size) {
  // find max value (for numerical stability)
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  for (int i = 0; i < size; i++) {
    x[i] /= sum;
  }
}

static int sample_argmax(float* probabilities, int n) {
  // return the index that has the highest probability
  int max_i = 0;
  float max_p = probabilities[0];
  for (int i = 1; i < n; i++) {
    if (probabilities[i] > max_p) {
      max_i = i;
      max_p = probabilities[i];
    }
  }
  return max_i;
}

static int sample_mult(float* probabilities, int n, float coin) {
  // sample index from probabilities (they must sum to 1!)
  // coin is a random number in [0, 1), usually from random_f32
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += probabilities[i];
    if (coin < cdf) {
      return i;
    }
  }
  return n - 1;
}

static int compare_probindex(const void* a, const void* b) {
  // Sort in descending probability.
  ProbIndex* a_ = (ProbIndex*)a;
  ProbIndex* b_ = (ProbIndex*)b;
  if (a_->prob > b_->prob) return -1;
  if (a_->prob < b_->prob) return 1;
  return 0;
}

static int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
  // top-p sampling (or "nucleus sampling") samples from the smallest set of
  // tokens that exceed probability topp. This way we never sample tokens that
  // have very low probabilities and are less likely to go "off the rails".
  // coin is a random number in [0, 1), usually from random_f32()

  int n0 = 0;
  // quicksort indices in descending order of probabilities
  // values smaller than (1 - topp) / (n - 1) cannot be part of the result
  // so for efficiency we crop these out as candidates before sorting
  const float cutoff = (1.0f - topp) / (n - 1);
  for (int i = 0; i < n; i++) {
    if (probabilities[i] >= cutoff) {
      probindex[n0].index = i;
      probindex[n0].prob = probabilities[i];
      n0++;
    }
  }
  qsort(probindex, (unsigned int)n0, sizeof(ProbIndex), compare_probindex);

  // truncate the list where cumulative probability exceeds topp
  float cumulative_prob = 0.0f;
  int last_idx = n0 - 1; // in case of rounding errors consider all elements
  for (int i = 0; i < n0; i++) {
    cumulative_prob += probindex[i].prob;
    if (cumulative_prob > topp) {
      last_idx = i;
      break; // we've exceeded topp by including last_idx
    }
  }

  // sample from the truncated list
  float r = coin * cumulative_prob;
  float cdf = 0.0f;
  for (int i = 0; i <= last_idx; i++) {
    cdf += probindex[i].prob;
    if (r < cdf) {
      return probindex[i].index;
    }
  }
  return probindex[last_idx].index; // in case of rounding errors
}

static unsigned int random_u32(unsigned long long* state) {
  // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
  *state ^= *state >> 12;
  *state ^= *state << 25;
  *state ^= *state >> 27;
  return (unsigned int)((*state * 0x2545F4914F6CDD1Dull) >> 32);
}

static float random_f32(unsigned long long* state) { // random float32 in [0,1)
  return (random_u32(state) >> 8) / 16777216.0f;
}

void sampler_init(Sampler* s, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
  if (!s) return;
  s->vocab_size = vocab_size;
  s->temperature = temperature;
  s->topp = topp;
  s->rng_state = rng_seed;
  static ProbIndex s_probindex[512];
  s->probindex = s_probindex;
}

void sampler_free(Sampler* s) {
  (void)s;
}

int sampler_sample(Sampler* s, float* logits) {
  if (!s || !logits) return 0;
  // sample the token given the logits and some hyperparameters
  int next;
  if (s->temperature == 0.0f) {
    // greedy argmax sampling: take the token with the highest probability
    next = sample_argmax(logits, s->vocab_size);
  } else {
    // Temperature scaling.
    for (int q = 0; q < s->vocab_size; q++) {
      logits[q] /= s->temperature;
    }
    // apply softmax to the logits to get the probabilities for next token
    softmax(logits, s->vocab_size);
    // flip a (float) coin (this is our source of entropy for sampling)
    float coin = random_f32(&s->rng_state);
    // we sample from this distribution to get the next token
    if (s->topp <= 0 || s->topp >= 1) {
      // simply sample from the predicted probability distribution
      next = sample_mult(logits, s->vocab_size, coin);
    } else {
      // top-p (nucleus) sampling, clamping the least likely tokens to zero
      next = sample_topp(logits, s->vocab_size, s->topp, s->probindex, coin);
    }
  }
  return next;
}
