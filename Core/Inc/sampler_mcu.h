// SPDX-License-Identifier: MIT
// Compatible with the llama2.c (Karpathy) checkpoint/weight layout (MIT License).
// Copyright (c) 2025 Andreas Schuh.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  float prob;
  int index;
} ProbIndex;

typedef struct {
  int vocab_size;
  ProbIndex* probindex; // buffer used in top-p sampling
  float temperature;
  float topp;
  unsigned long long rng_state;
} Sampler;

void sampler_init(Sampler* s, int vocab_size, float temperature, float topp, unsigned long long rng_seed);
void sampler_free(Sampler* s);

// Samples next token id from logits.
//
// Behavior:
//  - temperature == 0: greedy argmax
//  - otherwise: logits are scaled by 1/temperature, softmaxed, then sampled
//    either from the full distribution (topp<=0 or topp>=1) or using top-p.
//
// IMPORTANT: matches run_karpathy.c behavior and may modify logits in-place.
int sampler_sample(Sampler* s, float* logits);

#ifdef __cplusplus
}
#endif
