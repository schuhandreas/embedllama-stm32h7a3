// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Andreas Schuh.

/*
 * app.h
 *
 * Application logic for TinyStories inference on STM32.
 */

#ifndef APP_H
#define APP_H

#ifdef __cplusplus
extern "C" {
#endif

void App_Init(void);

/*
 * Runs one iteration of the application loop.
 * Intended to be called from the CubeMX-generated `while (1)` loop.
 */
void App_Run(void);

#ifdef __cplusplus
}
#endif

#endif /* APP_H */
