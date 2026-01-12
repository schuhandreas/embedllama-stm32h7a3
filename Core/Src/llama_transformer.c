// SPDX-License-Identifier: MIT
// Derived from llama2.c by Andrej Karpathy (MIT License).
// Portions/Modifications Copyright (c) 2025 Andreas Schuh.

/*
 * Transformer forward pass (Karpathy run.c-style) adapted for STM32.
 *
 * This file implements the core inference kernel:
 *  - token embedding lookup
 *  - per-layer attention (with KV cache) + MLP
 *  - final RMSNorm + classifier projection to logits
 *
 * Notes for MCU maintainers:
 *  - All tensors are plain contiguous float arrays.
 *  - The KV cache is pre-allocated and indexed as:
 *      cache[layer][pos][kv_dim]
 *    where kv_dim = (dim * n_kv_heads) / n_heads.
 *  - The inner dot products are optionally delegated to CMSIS-DSP
 *    (arm_dot_prod_f32) when LLAMA_USE_CMSIS_DSP is enabled.
 */

#include "llama_mcu.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(LLAMA_USE_CMSIS_DSP) && (LLAMA_USE_CMSIS_DSP)
#include "arm_math.h"
/* Wrapper so call sites stay identical regardless of DSP on/off. */
static inline float llama_dot_f32(const float *a, const float *b, uint32_t n)
{
    float32_t result;
    arm_dot_prod_f32(a, b, n, &result);
    return (float)result;
}
#else
/* Plain-C fallback dot product (slower, but requires no DSP library). */
static inline float llama_dot_f32(const float *a, const float *b, uint32_t n)
{
    float result = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
    {
        result += a[i] * b[i];
    }
    return result;
}
#endif

#define RMS_EPS 1e-5f

/*
 * RMSNorm: out[i] = x[i] * (1/sqrt(mean(x^2)+eps)) * weight[i]
 *
 * This is the normalization used by LLaMA-family models (not LayerNorm).
 */
static void rmsnorm(float *output,
                    const float *input,
                    const float *weight,
                    int size)
{
    float sum = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        sum += input[i] * input[i];
    }

    const float scale = 1.0f / sqrtf(sum / (float)size + RMS_EPS);
    for (int i = 0; i < size; ++i)
    {
        output[i] = input[i] * scale * weight[i];
    }
}

static void softmax(float *data, int count)
{
    /* Standard numerically-stable softmax using max subtraction. */
    float max_val = data[0];
    for (int i = 1; i < count; ++i)
    {
        if (data[i] > max_val)
        {
            max_val = data[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        data[i] = expf(data[i] - max_val);
        sum += data[i];
    }

    const float inv_sum = 1.0f / sum;
    for (int i = 0; i < count; ++i)
    {
        data[i] *= inv_sum;
    }
}

static void matmul(float *restrict out,
                   const float *restrict vec,
                   const float *restrict weight,
                   int n,
                   int d)
{
    /*
     * Matrix-vector multiply: out[d] = weight[d][n] * vec[n].
     *
     * Storage is row-major for weight: weight[row*n + col].
     */
    for (int row = 0; row < d; ++row)
    {
        const float *w_row = weight + (size_t)row * (size_t)n;
        out[row] = llama_dot_f32(w_row, vec, (uint32_t)n);
    }
}

float *llama_transformer_forward(Transformer *transformer,
                                 int token,
                                 int position)
{
    /*
     * Runs one transformer step for (token, position) and returns logits.
     *
     * Inputs:
     *  - token: previous token id (BOS=1 for the first step)
     *  - position: 0..seq_len-1
     *
     * Output:
     *  - pointer to state->logits (vocab_size floats)
     */
    if (!transformer)
    {
        return NULL;
    }

    Config *config = &transformer->config;
    TransformerWeights *weights = &transformer->weights;
    RunState *state = &transformer->state;

    const int dim = config->dim;
    const int hidden_dim = config->hidden_dim;
    const int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
    const int head_size = dim / config->n_heads;
    const int kv_mul = config->n_heads / config->n_kv_heads;
    const float inv_sqrt_head = 1.0f / sqrtf((float)head_size);

    /* x holds the current residual stream (dim floats). */
    float *x = state->x;
    memcpy(x, weights->token_embedding_table + (size_t)token * (size_t)dim, (size_t)dim * sizeof(float));

    for (int layer = 0; layer < config->n_layers; ++layer)
    {
        /* xb is a scratch buffer for normalized/temporary vectors (dim floats). */
        float *xb = state->xb;
        rmsnorm(xb, x, weights->rms_att_weight + (size_t)layer * (size_t)dim, dim);

        /*
         * KV cache is laid out as a single flat array:
         *   key_cache[layer][pos][kv_dim]
         *   value_cache[layer][pos][kv_dim]
         */
        const size_t kv_layer_offset = (size_t)layer * (size_t)config->seq_len * (size_t)kv_dim;
        state->k = state->key_cache + kv_layer_offset + (size_t)position * (size_t)kv_dim;
        state->v = state->value_cache + kv_layer_offset + (size_t)position * (size_t)kv_dim;

        matmul(state->q,
               xb,
               weights->wq + (size_t)layer * (size_t)dim * (size_t)dim,
               dim,
               dim);

        matmul(state->k,
               xb,
               weights->wk + (size_t)layer * (size_t)dim * (size_t)kv_dim,
               dim,
               kv_dim);

        matmul(state->v,
               xb,
               weights->wv + (size_t)layer * (size_t)dim * (size_t)kv_dim,
               dim,
               kv_dim);

        /* RoPE: rotate Q (and K) in-place using per-position cos/sin tables. */
        const float *freqs_cos = weights->freqs_cos;
        const float *freqs_sin = weights->freqs_sin;
        const int rope_stride = head_size / 2;
        for (int i = 0; i < dim; i += 2)
        {
            const int head_dim = i % head_size;
            float cos_val;
            float sin_val;
            if (freqs_cos && freqs_sin && position >= 0 && position < config->seq_len)
            {
                const int rope_idx = position * rope_stride + (head_dim / 2);
                cos_val = freqs_cos[rope_idx];
                sin_val = freqs_sin[rope_idx];
            }
            else
            {
                const float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
                const float angle = (float)position * freq;
                cos_val = cosf(angle);
                sin_val = sinf(angle);
            }

            const int rotate_vectors = (i < kv_dim) ? 2 : 1;
            for (int v = 0; v < rotate_vectors; ++v)
            {
                float *target = (v == 0) ? state->q : state->k;
                float v0 = target[i];
                float v1 = target[i + 1];
                target[i] = v0 * cos_val - v1 * sin_val;
                target[i + 1] = v0 * sin_val + v1 * cos_val;
            }
        }

        /*
         * Attention:
         *  - For each head, compute scores against all cached K up to position.
         *  - Softmax those scores.
         *  - Weighted sum cached V into xb.
         */
        for (int head = 0; head < config->n_heads; ++head)
        {
            float *q = state->q + head * head_size;
            float *att = state->att + head * config->seq_len;
            for (int t = 0; t <= position; ++t)
            {
                const float *k = state->key_cache + kv_layer_offset + (size_t)t * (size_t)kv_dim + (size_t)(head / kv_mul) * (size_t)head_size;
                const float score = llama_dot_f32(q, k, (uint32_t)head_size);
                att[t] = score * inv_sqrt_head;
            }
            softmax(att, position + 1);

            float *xb_head = xb + head * head_size;
            memset(xb_head, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= position; ++t)
            {
                const float weight = att[t];
                const float *v = state->value_cache + kv_layer_offset + (size_t)t * (size_t)kv_dim + (size_t)(head / kv_mul) * (size_t)head_size;
                for (int i = 0; i < head_size; ++i)
                {
                    xb_head[i] += weight * v[i];
                }
            }
        }

        /* Output projection (concat heads -> dim), then residual add. */
        matmul(state->xb2,
               xb,
               weights->wo + (size_t)layer * (size_t)dim * (size_t)dim,
               dim,
               dim);

        for (int i = 0; i < dim; ++i)
        {
            x[i] += state->xb2[i];
        }

        /* FFN/MLP block (SwiGLU variant): rmsnorm -> (w1,w3) -> silu(w1) * w3 -> w2 -> residual add */
        rmsnorm(xb, x, weights->rms_ffn_weight + (size_t)layer * (size_t)dim, dim);

        matmul(state->hb,
               xb,
               weights->w1 + (size_t)layer * (size_t)dim * (size_t)hidden_dim,
               dim,
               hidden_dim);

        matmul(state->hb2,
               xb,
               weights->w3 + (size_t)layer * (size_t)dim * (size_t)hidden_dim,
               dim,
               hidden_dim);

        for (int i = 0; i < hidden_dim; ++i)
        {
            const float val = state->hb[i];
            const float activated = val / (1.0f + expf(-val));
            state->hb[i] = activated * state->hb2[i];
        }

        matmul(xb,
               state->hb,
               weights->w2 + (size_t)layer * (size_t)hidden_dim * (size_t)dim,
               hidden_dim,
               dim);

        for (int i = 0; i < dim; ++i)
        {
            x[i] += xb[i];
        }
    }

    /* Final RMSNorm then classifier projection to logits. */
    rmsnorm(x, x, weights->rms_final_weight, dim);

    matmul(state->logits,
           x,
           weights->wcls,
           dim,
           config->vocab_size);

    return state->logits;
}
