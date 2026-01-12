// SPDX-License-Identifier: MIT
// Based on the llama2.c (Karpathy) runtime structures and checkpoint layout (MIT License).
// Modifications and MCU-specific adaptation Copyright (c) 2025 Andreas Schuh.

#ifndef LLAMA_MCU_H
#define LLAMA_MCU_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    /* Model dimensionality of the residual stream (a.k.a. embedding size). */
    int dim;
    /* MLP hidden size (often ~2-4x dim, model-dependent). */
    int hidden_dim;
    /* Number of transformer blocks. */
    int n_layers;
    /* Number of attention heads for queries. */
    int n_heads;
    /* Number of KV heads (for grouped-query attention). */
    int n_kv_heads;
    /* Vocabulary size (token ids are in [0, vocab_size)). */
    int vocab_size;
    /* Maximum context length / KV cache length. */
    int seq_len;
} Config;

typedef struct {
    /* Token embedding table: [vocab_size][dim] */
    const float *token_embedding_table;
    /* RMSNorm weights per layer: [n_layers][dim] */
    const float *rms_att_weight;
    const float *rms_ffn_weight;
    /* Final RMSNorm weights: [dim] */
    const float *rms_final_weight;
    /* Attention projections (packed by layer):
     *  - wq: [n_layers][dim][dim]
     *  - wk: [n_layers][dim][kv_dim]
     *  - wv: [n_layers][dim][kv_dim]
     *  - wo: [n_layers][dim][dim]
     */
    const float *wq;
    const float *wk;
    const float *wv;
    const float *wo;
    /* MLP weights (packed by layer):
     *  - w1: [n_layers][hidden_dim][dim]
     *  - w2: [n_layers][dim][hidden_dim]
     *  - w3: [n_layers][hidden_dim][dim]
     */
    const float *w1;
    const float *w2;
    const float *w3;
    /* Optional RoPE lookup tables: [seq_len][head_size/2] each. */
    const float *freqs_cos;
    const float *freqs_sin;
    /* Classifier weights: [vocab_size][dim] (may be shared with embeddings). */
    const float *wcls;
} TransformerWeights;

typedef struct {
    /*
     * Scratch buffers and caches used during forward passes.
     *
     * In this MCU port these point to static AXI SRAM buffers.
     */
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *logits;
    /* KV cache storage for all layers/positions (flattened). */
    float *key_cache;
    float *value_cache;
} RunState;

typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
} Transformer;

int llama_malloc_run_state(RunState *state, const Config *config);
void llama_free_run_state(RunState *state);

int llama_init_from_flash(Transformer *transformer,
                          const uint8_t *buffer,
                          size_t length);

void llama_reset_state(Transformer *transformer);

float *llama_transformer_forward(Transformer *transformer,
                                 int token,
                                 int position);

int llama_argmax(const float *values, int count);

#endif /* LLAMA_MCU_H */
