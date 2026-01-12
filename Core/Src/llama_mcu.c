// SPDX-License-Identifier: MIT
// Implements a loader/runtime for the llama2.c (Karpathy) checkpoint format (MIT).
// Original embedded/flash-loader implementation and modifications Copyright (c) 2025 Andreas Schuh.


/*
 * Model loader + runtime state for the Karpathy run.c transformer format.
 *
 * Responsibilities:
 *  - Parse the model header/config from a memory-mapped blob in Flash
 *  - Point TransformerWeights fields into that blob (no copying)
 *  - Provide a RunState with pre-allocated scratch buffers and KV cache
 *
 * MCU constraints:
 *  - This port avoids malloc by using statically allocated buffers placed in
 *    AXI SRAM (see the .axisram section in the linker script).
 *  - The static buffers in this file are sized for the TinyStories "stories260K"
 *    style config; if you change model sizes, you must adjust these buffers
 *    (or re-introduce dynamic allocation).
 */

#include "llama_mcu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Static allocation of RunState buffers in AXI SRAM sized for stories260K model.
 *
 * Example config (TinyStories 260K):
 *  - dim=64, hidden=172, layers=5, heads=8, kv_heads=4, vocab=512, seq_len=512
 *  - kv_dim = (dim * kv_heads) / heads = 32
 *  - per-cache = layers * seq_len * kv_dim = 5 * 512 * 32 = 81920 floats
 *  - att buffer = heads * seq_len = 4096 floats
 */
__attribute__((section(".axisram"))) static float run_x[64];
__attribute__((section(".axisram"))) static float run_xb[64];
__attribute__((section(".axisram"))) static float run_xb2[64];
__attribute__((section(".axisram"))) static float run_hb[172];
__attribute__((section(".axisram"))) static float run_hb2[172];
__attribute__((section(".axisram"))) static float run_q[64];
__attribute__((section(".axisram"))) static float run_att[4096];
__attribute__((section(".axisram"))) static float run_logits[512];
__attribute__((section(".axisram"))) static float run_key_cache[81920];
__attribute__((section(".axisram"))) static float run_value_cache[81920];

#ifndef MAX_DIM
#define MAX_DIM 512
#endif
#ifndef MAX_HIDDEN_DIM
#define MAX_HIDDEN_DIM 4096
#endif
#ifndef MAX_LAYERS
#define MAX_LAYERS 32
#endif
#ifndef MAX_HEADS
#define MAX_HEADS 32
#endif
#ifndef MAX_KV_HEADS
#define MAX_KV_HEADS 32
#endif
#ifndef MAX_VOCAB
#define MAX_VOCAB 32768
#endif
#ifndef MAX_SEQ_LEN
#define MAX_SEQ_LEN 2048
#endif

#define AK42_MAGIC 0x616b3432U

/* Read a little-endian i32 from an unaligned byte buffer. */
static int32_t read_le_i32(const uint8_t *data)
{
    return (int32_t)(data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24));
}

/*
 * Compute the expected count of float32 parameters for a given config.
 * Used as a sanity check that the Flash blob is large enough.
 */
static size_t expected_float_count(const Config *config, int shared_classifier)
{
    const size_t dim = (size_t)config->dim;
    const size_t hidden = (size_t)config->hidden_dim;
    const size_t layers = (size_t)config->n_layers;
    const size_t heads = (size_t)config->n_heads;
    const size_t kv_heads = (size_t)config->n_kv_heads;
    const size_t vocab = (size_t)config->vocab_size;
    const size_t seq_len = (size_t)config->seq_len;
    const size_t head_size = dim / heads;
    const size_t kv_dim = head_size * kv_heads;
    size_t total = 0;

    total += vocab * dim;                     /* token_embedding_table */
    total += layers * dim;                    /* rms_att */
    total += layers * dim * (heads * head_size); /* wq */
    total += layers * dim * kv_dim;           /* wk */
    total += layers * dim * kv_dim;           /* wv */
    total += layers * (heads * head_size) * dim; /* wo */
    total += layers * dim;                    /* rms_ffn */
    total += layers * hidden * dim;           /* w1 */
    total += layers * dim * hidden;           /* w2 */
    total += layers * hidden * dim;           /* w3 */
    total += dim;                             /* rms_final */
    total += seq_len * head_size / 2;         /* freqs cos */
    total += seq_len * head_size / 2;         /* freqs sin */
    if (!shared_classifier)
    {
        total += vocab * dim;                 /* classifier */
    }

    return total;
}

int llama_malloc_run_state(RunState *state, const Config *config)
{
    /*
     * Bind statically allocated buffers to the RunState.
     *
     * This mirrors Karpathy's malloc-based implementation, but all memory is
     * pre-reserved to avoid fragmentation and simplify MCU bring-up.
     */
    const int dim = config->dim;
    const int hidden_dim = config->hidden_dim;
    const int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
    const size_t cache_size = (size_t)config->n_layers * (size_t)config->seq_len * (size_t)kv_dim;
    const size_t att_size = (size_t)config->n_heads * (size_t)config->seq_len;

    memset(state, 0, sizeof(*state));

    /* Use statically allocated buffers in AXI SRAM */
    state->x = run_x;
    state->xb = run_xb;
    state->xb2 = run_xb2;
    state->hb = run_hb;
    state->hb2 = run_hb2;
    state->q = run_q;
    state->att = run_att;
    state->logits = run_logits;
    state->key_cache = run_key_cache;
    state->value_cache = run_value_cache;

    /* Clear the buffers */
    memset(state->x, 0, (size_t)dim * sizeof(float));
    memset(state->xb, 0, (size_t)dim * sizeof(float));
    memset(state->xb2, 0, (size_t)dim * sizeof(float));
    memset(state->hb, 0, (size_t)hidden_dim * sizeof(float));
    memset(state->hb2, 0, (size_t)hidden_dim * sizeof(float));
    memset(state->q, 0, (size_t)dim * sizeof(float));
    memset(state->att, 0, att_size * sizeof(float));
    memset(state->logits, 0, (size_t)config->vocab_size * sizeof(float));
    memset(state->key_cache, 0, cache_size * sizeof(float));
    memset(state->value_cache, 0, cache_size * sizeof(float));

    state->k = NULL;
    state->v = NULL;

    return 0;
}

void llama_free_run_state(RunState *state)
{
    if (!state)
    {
        return;
    }

    /* Static buffers - nothing to free, just clear pointers */
    memset(state, 0, sizeof(*state));
}

void llama_reset_state(Transformer *transformer)
{
    /* Clears scratch buffers and KV cache between stories. */
    if (!transformer)
    {
        return;
    }

    RunState *state = &transformer->state;
    const Config *config = &transformer->config;
    const int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
    const size_t cache_size = (size_t)config->n_layers * (size_t)config->seq_len * (size_t)kv_dim;
    const size_t att_size = (size_t)config->n_heads * (size_t)config->seq_len;

    if (state->x) memset(state->x, 0, (size_t)config->dim * sizeof(float));
    if (state->xb) memset(state->xb, 0, (size_t)config->dim * sizeof(float));
    if (state->xb2) memset(state->xb2, 0, (size_t)config->dim * sizeof(float));
    if (state->hb) memset(state->hb, 0, (size_t)config->hidden_dim * sizeof(float));
    if (state->hb2) memset(state->hb2, 0, (size_t)config->hidden_dim * sizeof(float));
    if (state->q) memset(state->q, 0, (size_t)config->dim * sizeof(float));
    if (state->att) memset(state->att, 0, att_size * sizeof(float));
    if (state->logits) memset(state->logits, 0, (size_t)config->vocab_size * sizeof(float));
    if (state->key_cache) memset(state->key_cache, 0, cache_size * sizeof(float));
    if (state->value_cache) memset(state->value_cache, 0, cache_size * sizeof(float));
    state->k = NULL;
    state->v = NULL;
}

static int parse_legacy_checkpoint(const uint8_t *buf, size_t len,
                                   Config *cfg, int *shared_classifier,
                                   const uint8_t **weights_base, size_t *weights_bytes)
{
    /* Legacy header: config is stored as 7 int32 fields at the start of the blob. */
    if (!buf || len < sizeof(Config)) {
        return -1;
    }

    size_t offset = 0;
    cfg->dim = read_le_i32(buf + offset); offset += 4;
    cfg->hidden_dim = read_le_i32(buf + offset); offset += 4;
    cfg->n_layers = read_le_i32(buf + offset); offset += 4;
    cfg->n_heads = read_le_i32(buf + offset); offset += 4;
    cfg->n_kv_heads = read_le_i32(buf + offset); offset += 4;
    cfg->vocab_size = read_le_i32(buf + offset); offset += 4;
    cfg->seq_len = read_le_i32(buf + offset); offset += 4;

    if (cfg->vocab_size > 0) {
        *shared_classifier = 1;
    } else {
        *shared_classifier = 0;
        cfg->vocab_size = -cfg->vocab_size;
    }

    if (offset > len) {
        return -1;
    }

    *weights_base = buf + offset;
    *weights_bytes = len - offset;
    return 0;
}

static int parse_header_v1(const uint8_t *buf, size_t len,
                           Config *cfg, int *shared_classifier,
                           const uint8_t **weights_base, size_t *weights_bytes)
{
    /*
     * New header: 256-byte header beginning with magic 'ak42' + version.
     * The weights payload starts at offset 256.
     */
    if (!buf || len < 256) return -1;

    uint32_t magic = (uint32_t)buf[0] |
                     ((uint32_t)buf[1] << 8) |
                     ((uint32_t)buf[2] << 16) |
                     ((uint32_t)buf[3] << 24);
    if (magic != AK42_MAGIC) {
        return -2;
    }

    size_t offset = 4;
    const int version = read_le_i32(buf + offset);
    if (version != 1) {
        return -3;
    }
    offset += 4;

    cfg->dim = read_le_i32(buf + offset); offset += 4;
    cfg->hidden_dim = read_le_i32(buf + offset); offset += 4;
    cfg->n_layers = read_le_i32(buf + offset); offset += 4;
    cfg->n_heads = read_le_i32(buf + offset); offset += 4;
    cfg->n_kv_heads = read_le_i32(buf + offset); offset += 4;
    cfg->vocab_size = read_le_i32(buf + offset); offset += 4;
    cfg->seq_len = read_le_i32(buf + offset); offset += 4;

    if (cfg->vocab_size < 0) {
        *shared_classifier = 0;
        cfg->vocab_size = -cfg->vocab_size;
    } else {
        *shared_classifier = 1;
    }

    offset = 256U;
    if (offset > len) {
        return -4;
    }

    *weights_base = buf + offset;
    *weights_bytes = len - offset;
    return 0;
}

static int parse_checkpoint(const uint8_t *buf, size_t len,
                            Config *cfg, int *shared_classifier,
                            const uint8_t **weights_base, size_t *weights_bytes)
{
    /* Dispatch based on the first 4 bytes: either 'ak42' header or legacy format. */
    if (!buf || len < sizeof(Config)) {
        return -1;
    }

    if (len >= 4) {
        uint32_t marker = (uint32_t)buf[0] |
                          ((uint32_t)buf[1] << 8) |
                          ((uint32_t)buf[2] << 16) |
                          ((uint32_t)buf[3] << 24);
        if (marker == AK42_MAGIC) {
            return parse_header_v1(buf, len, cfg, shared_classifier, weights_base, weights_bytes);
        }
    }

    return parse_legacy_checkpoint(buf, len, cfg, shared_classifier, weights_base, weights_bytes);
}

int llama_init_from_flash(Transformer *transformer,
                          const uint8_t *buffer,
                          size_t length)
{
    /*
     * Initialize a Transformer from a memory-mapped checkpoint blob.
     *
     * No weights are copied: TransformerWeights fields are pointers into Flash.
     * RunState buffers are allocated (static AXI SRAM) and cleared.
     */
    if (!transformer || !buffer || length < sizeof(Config))
    {
        return -1;
    }

    memset(transformer, 0, sizeof(*transformer));

    Config config;
    int shared_classifier = 0;
    const uint8_t *wbase = NULL;
    size_t wbytes = 0;

    static int s_dump_printed = 0;
    if (!s_dump_printed)
    {
        printf("Weights ptr=%p len=%lu\r\n",
            (const void *)buffer,
            (unsigned long)length);

        printf("Weights first 16 bytes:\r\n");
        for (size_t i = 0; i < 16 && i < length; ++i)
        {
            printf("%02x%s", buffer[i], ((i + 1U) % 16U == 0U || i + 1U == 16U || i + 1U == length) ? "" : " ");
        }
        printf("\r\n");
        s_dump_printed = 1;
    }

    int rc = parse_checkpoint(buffer, length, &config, &shared_classifier, &wbase, &wbytes);
    if (rc != 0)
    {
        if (rc == -2)
        {
            printf("Invalid model magic\r\n");
        }
        else if (rc == -3)
        {
            printf("Unsupported model version\r\n");
        }
        return rc;
    }

    static int s_config_printed = 0;
    if (!s_config_printed)
    {
        printf("Model config: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d shared=%d\r\n",
           config.dim, config.hidden_dim, config.n_layers, config.n_heads,
           config.n_kv_heads, config.vocab_size, config.seq_len, shared_classifier);
        s_config_printed = 1;
    }

    if (config.dim <= 0 || config.dim > MAX_DIM) return -10;
    if (config.hidden_dim <= 0 || config.hidden_dim > MAX_HIDDEN_DIM) return -11;
    if (config.n_layers <= 0 || config.n_layers > MAX_LAYERS) return -12;
    if (config.n_heads <= 0 || config.n_heads > MAX_HEADS) return -13;
    if (config.n_kv_heads <= 0 || config.n_kv_heads > MAX_KV_HEADS) return -14;
    if (config.vocab_size <= 0 || config.vocab_size > MAX_VOCAB) return -15;
    if (config.seq_len <= 0 || config.seq_len > MAX_SEQ_LEN) return -16;

    /* Hard-locked TinyStories 260K config for this target board. */
    {
        const int expected_dim = 64;
        const int expected_hidden = 172;
        const int expected_layers = 5;
        const int expected_heads = 8;
        const int expected_kv_heads = 4;
        const int expected_vocab = 512;
        const int expected_seq_len = 512;

        if (config.dim != expected_dim ||
            config.hidden_dim != expected_hidden ||
            config.n_layers != expected_layers ||
            config.n_heads != expected_heads ||
            config.n_kv_heads != expected_kv_heads ||
            config.vocab_size != expected_vocab ||
            config.seq_len != expected_seq_len)
        {
            printf("Unsupported model config for this firmware\r\n");
            printf("Expected: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d\r\n",
                   expected_dim, expected_hidden, expected_layers, expected_heads,
                   expected_kv_heads, expected_vocab, expected_seq_len);
            printf("Got:      dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq_len=%d\r\n",
                   config.dim, config.hidden_dim, config.n_layers, config.n_heads,
                   config.n_kv_heads, config.vocab_size, config.seq_len);
            return -17;
        }
    }

    /* Validate blob length using the config-derived parameter count. */
    const size_t floats_needed = expected_float_count(&config, shared_classifier);
    const size_t bytes_needed = floats_needed * sizeof(float);
    if (bytes_needed > wbytes)
    {
        printf("Model payload too small\r\n");
        return -20;
    }

    transformer->config = config;

    const size_t dim = (size_t)config.dim;
    const size_t head_size = dim / (size_t)config.n_heads;
    const size_t kv_dim = head_size * (size_t)config.n_kv_heads;
    const size_t layers = (size_t)config.n_layers;
    const size_t hidden = (size_t)config.hidden_dim;
    const size_t vocab = (size_t)config.vocab_size;

    TransformerWeights *weights = &transformer->weights;
    memset(weights, 0, sizeof(*weights));

    size_t offset = 0;

    /*
     * Weight layout matches Karpathy run.c: a single contiguous float array.
     * SET_PTR consumes 'count' floats and assigns weights->name to that region.
     */
    #define SET_PTR(name, count)                                                   \
        do {                                                                       \
            size_t bytes = (size_t)(count) * sizeof(float);                        \
            if (offset + bytes > wbytes) {                                         \
                printf("Model section overflow: %s\r\n", #name);                  \
                return -30;                                                        \
            }                                                                      \
            weights->name = (const float *)(wbase + offset);                        \
            offset += bytes;                                                       \
        } while (0)

    SET_PTR(token_embedding_table, vocab * dim);
    SET_PTR(rms_att_weight, layers * dim);
    SET_PTR(wq, layers * dim * (size_t)(config.n_heads * head_size));
    SET_PTR(wk, layers * dim * kv_dim);
    SET_PTR(wv, layers * dim * kv_dim);
    SET_PTR(wo, layers * (size_t)(config.n_heads * head_size) * dim);
    SET_PTR(rms_ffn_weight, layers * dim);
    SET_PTR(w1, layers * hidden * dim);
    SET_PTR(w2, layers * dim * hidden);
    SET_PTR(w3, layers * hidden * dim);
    SET_PTR(rms_final_weight, dim);

    /*
     * RoPE tables are optional in this project:
     *  - if present: use precomputed freqs_cos/sin
     *  - else: compute sin/cos on the fly (slower)
     */
    const size_t rope_floats = (size_t)config.seq_len * head_size / 2U;
    if (offset + rope_floats * sizeof(float) * 2U <= wbytes)
    {
        SET_PTR(freqs_cos, rope_floats);
        SET_PTR(freqs_sin, rope_floats);
    }
    else
    {
        weights->freqs_cos = NULL;
        weights->freqs_sin = NULL;
    }

    if (shared_classifier)
    {
        weights->wcls = weights->token_embedding_table;
    }
    else
    {
        SET_PTR(wcls, vocab * dim);
    }

    #undef SET_PTR

    if (llama_malloc_run_state(&transformer->state, &transformer->config) != 0)
    {
        return -40;
    }

    return 0;
}

int llama_argmax(const float *values, int count)
{
    if (!values || count <= 0)
    {
        return -1;
    }

    int best_index = 0;
    float best_value = values[0];
    for (int i = 1; i < count; ++i)
    {
        if (values[i] > best_value)
        {
            best_value = values[i];
            best_index = i;
        }
    }

    return best_index;
}
