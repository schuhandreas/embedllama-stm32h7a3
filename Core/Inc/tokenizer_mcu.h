// SPDX-License-Identifier: MIT
// Compatible with the llama2.c (Karpathy) checkpoint/weight layout (MIT License).
// Copyright (c) 2025 Andreas Schuh.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  const char* str;
  int id;
} TokenIndex;

typedef struct {
  /*
   * Token vocabulary as pointers into the token blob.
   *
   * IMPORTANT: strings are not NUL-terminated; use vocab_lens[i] when copying.
   */
  const char** vocab;          // pointers into a contiguous blob
  const float* vocab_scores;   // pointers into the same blob
  const uint16_t* vocab_lens;   // lengths for vocab[i]
  const TokenIndex* sorted_vocab; // optional; not used for decode-only
  int vocab_size;
  uint32_t max_token_length;
  uint8_t byte_pieces[512];

  // backing store for vocab strings; owned externally
  const uint8_t* blob;
  size_t blob_len;
} Tokenizer;

// Initialize tokenizer from a tok512.bin-style blob.
// Returns 0 on success, <0 on failure.
int tokenizer_init_from_blob(Tokenizer* t, const uint8_t* blob, size_t blob_len, int vocab_size);

// Decode a token id into a printable piece (string pointer).
//
// Notes:
//  - Returned pointer is valid until the next tokenizer_decode() call.
//  - Uses an internal static buffer, so it is not re-entrant/thread-safe.
//  - Applies SentencePiece BOS whitespace stripping (prev_token==1).
//  - Maps <0xHH> tokens to single-byte strings.
const char* tokenizer_decode(const Tokenizer* t, int prev_token, int token);

// Print piece safely to stdout (filters control bytes).
void tokenizer_safe_printf(const char* piece);

#ifdef __cplusplus
}
#endif
