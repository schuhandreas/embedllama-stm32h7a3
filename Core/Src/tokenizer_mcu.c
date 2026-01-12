// SPDX-License-Identifier: MIT
// Derived from llama2.c by Andrej Karpathy (MIT License).
// Portions/Modifications Copyright (c) 2025 Andreas Schuh.

/*
 * Tokenizer implementation compatible with Karpathy's TinyStories tok512.bin.
 *
 * What this file does:
 *  - Parses a token blob (tok512.bin-like) and stores pointers/lengths into it.
 *  - Decodes token ids to printable pieces (including <0xHH> byte tokens).
 *  - Prints decoded pieces safely over a UART/terminal.
 *
 * MCU notes:
 *  - No dynamic allocation: vocab pointers/scores/lengths live in static arrays.
 *  - tokenizer_decode() uses a static scratch buffer and is not re-entrant.
 */

#include "tokenizer_mcu.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

// tok512.bin format (Karpathy):
//   int32  max_token_length
//   repeated vocab_size times:
//     float vocab_score
//     int32 len
//     char[len] bytes (NOT NUL-terminated)
//
// The blob is little-endian and can be memory-mapped in flash.

/* Read a little-endian int32 from p (no alignment required). */
static int read_i32_le(const uint8_t* p, size_t remaining, int32_t* out) {
  if (remaining < 4) return -1;
  // little-endian
  *out = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
  return 0;
}

/* Read a little-endian IEEE754 float32 from p (no alignment required). */
static int read_f32_le(const uint8_t* p, size_t remaining, float* out) {
  if (remaining < 4) return -1;
  uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
  float f;
  memcpy(&f, &u, sizeof(float));
  *out = f;
  return 0;
}

int tokenizer_init_from_blob(Tokenizer* t, const uint8_t* blob, size_t blob_len, int vocab_size) {
  if (!t || !blob) return -1;
  if (vocab_size <= 0) return -2;

  memset(t, 0, sizeof(*t));
  t->blob = blob;
  t->blob_len = blob_len;
  t->vocab_size = vocab_size;

  for (int i = 0; i < 256; i++) {
    t->byte_pieces[i * 2] = (uint8_t)i;
    t->byte_pieces[i * 2 + 1] = 0;
  }

  // Layout: no malloc.
  // Parse once and keep pointers into the blob plus a length table.
  // Static arrays are sized for the expected TinyStories vocab (512).
  static const char* s_vocab_ptrs[512];
  static float s_scores[512];
  static uint16_t s_lens[512];

  if (vocab_size > (int)(sizeof(s_vocab_ptrs) / sizeof(s_vocab_ptrs[0]))) return -3;

  size_t off = 0;
  int32_t max_len = 0;
  if (read_i32_le(blob + off, blob_len - off, &max_len) != 0) return -4;
  off += 4;
  if (max_len <= 0 || max_len > 1024) return -5;
  t->max_token_length = (uint32_t)max_len;

  for (int i = 0; i < vocab_size; i++) {
    float score = 0.0f;
    int32_t len = 0;
    if (read_f32_le(blob + off, blob_len - off, &score) != 0) return -6;
    off += 4;
    if (read_i32_le(blob + off, blob_len - off, &len) != 0) return -7;
    off += 4;
    if (len < 0) return -8;
    if (len > 65535) return -10;
    if ((size_t)len > (blob_len - off)) return -9;

    s_scores[i] = score;
    s_vocab_ptrs[i] = (const char*)(blob + off);
    s_lens[i] = (uint16_t)len;
    off += (size_t)len;
  }

  t->vocab = s_vocab_ptrs;
  t->vocab_scores = s_scores;
  t->vocab_lens = s_lens;
  t->sorted_vocab = NULL; // not used for decode-only
  return 0;
}

const char* tokenizer_decode(const Tokenizer* t, int prev_token, int token) {
  if (!t || !t->vocab) return NULL;
  if (token < 0 || token >= t->vocab_size) return NULL;

  const char* piece = t->vocab[token];
  if (!piece) return NULL;

  uint16_t piece_len = 0;
  if (t->vocab_lens) piece_len = t->vocab_lens[token];

  // NOTE: strings in blob are not NUL-terminated; copy using recorded length.
  static char s_buf[256];

  size_t n = (size_t)piece_len;
  if (n >= sizeof(s_buf)) n = sizeof(s_buf) - 1;
  memcpy(s_buf, piece, n);
  s_buf[n] = '\0';

  // SentencePiece convention: strip the leading space when it follows BOS.
  const char* out = s_buf;
  if (prev_token == 1 && out[0] == ' ') out++;

  // handle <0xHH> byte tokens by mapping them to a single-byte string
  // (stored in t->byte_pieces as 256 NUL-terminated 1-byte strings).
  unsigned char byte_val;
  if (sscanf(out, "<0x%02hhX>", &byte_val) == 1) {
    return (const char*)t->byte_pieces + ((int)byte_val) * 2;
  }
  return out;
}

void tokenizer_safe_printf(const char* piece) {
  // UART/terminal friendly printing:
  //  - drop control bytes (except whitespace)
  //  - normalize tabs into spaces
  if (!piece) return;
  if (piece[0] == '\0') return;
  if (piece[1] == '\0') {
    unsigned char byte_val = (unsigned char)piece[0];
    if (!(isprint(byte_val) || isspace(byte_val))) {
      return;
    }
  }
  // Terminals typically expand '\t' into large gaps; normalize to spaces.
  if (strchr(piece, '\t') == NULL)
  {
    printf("%s", piece);
    return;
  }
  for (const char* p = piece; *p; ++p)
  {
    char c = *p;
    if (c == '\t') c = ' ';
    putchar(c);
  }
}
