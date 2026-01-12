// SPDX-License-Identifier: MIT
// Compatible with the llama2.c (Karpathy) checkpoint/weight layout (MIT License).
// Copyright (c) 2025 Andreas Schuh.

#pragma once

#include <stddef.h>
#include <stdint.h>

// These symbols are provided by the linker from the objcopy-generated object.
// Names are injected via compiler definitions TOKENIZER_START_SYMBOL / TOKENIZER_END_SYMBOL.

#ifndef TOKENIZER_START_SYMBOL
#error "TOKENIZER_START_SYMBOL not defined (CMake should define it when tok512.bin exists)"
#endif
#ifndef TOKENIZER_END_SYMBOL
#error "TOKENIZER_END_SYMBOL not defined (CMake should define it when tok512.bin exists)"
#endif

extern const uint8_t TOKENIZER_START_SYMBOL[];
extern const uint8_t TOKENIZER_END_SYMBOL[];

static inline const uint8_t* tok512_data(void) {
  return TOKENIZER_START_SYMBOL;
}

static inline size_t tok512_size(void) {
  return (size_t)(TOKENIZER_END_SYMBOL - TOKENIZER_START_SYMBOL);
}
