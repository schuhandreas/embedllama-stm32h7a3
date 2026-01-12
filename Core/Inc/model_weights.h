// SPDX-License-Identifier: MIT
// Compatible with the llama2.c (Karpathy) checkpoint/weight layout (MIT License).
// Copyright (c) 2025 Andreas Schuh.

#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#ifndef MODEL_WEIGHTS_START_SYMBOL
#error "MODEL_WEIGHTS_START_SYMBOL is not defined"
#endif
#ifndef MODEL_WEIGHTS_END_SYMBOL
#error "MODEL_WEIGHTS_END_SYMBOL is not defined"
#endif

extern const uint8_t MODEL_WEIGHTS_START_SYMBOL[];
extern const uint8_t MODEL_WEIGHTS_END_SYMBOL[];

static inline const uint8_t *model_weights_data(void)
{
    return MODEL_WEIGHTS_START_SYMBOL;
}

static inline size_t model_weights_size(void)
{
    return (size_t)(MODEL_WEIGHTS_END_SYMBOL - MODEL_WEIGHTS_START_SYMBOL);
}

#endif /* MODEL_WEIGHTS_H */
