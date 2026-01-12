// SPDX-License-Identifier: MIT
// Derived from llama2.c by Andrej Karpathy (MIT License).
// Portions/Modifications Copyright (c) 2025 Andreas Schuh.

/*
 * app.c
 *
 * TinyStories application logic for STM32.
 *
 * This file intentionally contains all custom/inference code that would otherwise
 * be overwritten by STM32CubeMX regeneration of main.c. The CubeMX-generated
 * main.c should only do hardware init and call App_Init()/App_Run().
 *
 * Key design point (similar spirit to llama2.c/run.c):
 * - Model weights are embedded at build time and accessed in-place from
 *   memory-mapped Flash (no full weight copy into RAM).
 * - Only activations, KV cache, and working buffers live in RAM.
 */

#include "app.h"
#include "main.h" // For Error_Handler, HAL, BSP, etc.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_weights.h"
#include "llama_mcu.h"
#include "tokenizer_blob.h"
#include "tokenizer_mcu.h"
#include "sampler_mcu.h"

#include "stm32h7xx_hal_rcc.h"
#include "stm32h7xx_hal_rcc_ex.h"

#if defined(LLAMA_CMSIS_DSP_PROBE) && defined(LLAMA_HAVE_ARM_MATH_H) && (LLAMA_HAVE_ARM_MATH_H != 0)
  #include "arm_math.h"
#endif

// ----------------------------------------------------------------------------
// Configuration knobs
// ----------------------------------------------------------------------------

#ifndef UART_INPUT_DEBUG
#define UART_INPUT_DEBUG 0
#endif

#ifndef UART_PROBE_DEBUG
#define UART_PROBE_DEBUG 0
#endif

static const int g_prompt_max_chars = 160;
static const int g_prompt_max_tokens = 256;
// Above caps are sized to keep stack/local buffers small on the MCU while
// allowing typical short prompts for TinyStories.

// ----------------------------------------------------------------------------
// Global application state
//
// App_Init() builds/initializes these once, and App_Run() reuses them for each
// interactive generation.
// ----------------------------------------------------------------------------

static Transformer g_transformer;
static int g_llm_token = 1;
static int g_llm_pos = 0;
static Tokenizer g_tokenizer;
static int g_prev_token = 1;
static Sampler g_sampler;
static int g_startup_banner_printed = 0;

static const int g_story_steps_default = 256;
static const float g_temperature = 1.0f;
static const float g_topp = 0.9f;
static const unsigned long long g_seed_override = 0;

typedef struct {
  const char* str;
  int id;
} TokIdx;

// Tokenizer acceleration:
// We keep a sorted vocab index and a local copy of vocab strings in AXI SRAM.
// This avoids heap allocations and makes repeated prompt encoding faster.
__attribute__((section(".axisram"))) static TokIdx s_sorted_vocab_axis[512];
__attribute__((section(".axisram"))) static char s_vocab_storage_axis[512][256];
static int s_sorted_vocab_built = 0;

// Prevent the compiler from optimizing away memory benchmark loops.
static volatile uint32_t g_mem_bench_sink = 0;

// ----------------------------------------------------------------------------
// Private helpers
// ----------------------------------------------------------------------------

static void uart_rx_probe_once(void);
static int cmp_tokidx(const void* a, const void* b);
static int str_lookup(const char* str, TokIdx* sorted_vocab, int vocab_size);
static TokIdx* get_sorted_vocab(const Tokenizer* t);
static void encode_prompt(const Tokenizer* t, const char* text, int* tokens, int* n_tokens);
static int read_line(char* buf, int buf_len);
static void strip_legacy_prompt_params(char* line);
static void enable_cycle_counter_once(void);
static unsigned long long mix_seed(unsigned long long x);
static unsigned long long default_rng_seed_time_like(void);
static int dwt_cycle_counter_init(void);
static inline uint32_t dwt_cycles(void);
static inline void bench_barrier(void);
static inline int dcache_enabled(void);
static inline void dcache_clean_invalidate_all_if_enabled(void);
static void print_mbps(uint32_t cycles, uint32_t bytes, uint32_t hz);
static void memory_bench_startup_once(const uint8_t* flash_ptr, size_t flash_len);

// ----------------------------------------------------------------------------
// Public API (called from CubeMX main.c)
// ----------------------------------------------------------------------------

void App_Init(void)
{
  // Make printf() unbuffered over the UART retarget.
  setvbuf(stdout, NULL, _IONBF, 0);

#if defined(LLAMA_CMSIS_DSP_PROBE)
#if defined(LLAMA_HAVE_ARM_MATH_H) && (LLAMA_HAVE_ARM_MATH_H != 0)
  {
    // Optional: a tiny runtime probe to confirm CMSIS-DSP is wired correctly.
    printf("CMSIS-DSP probe: CMSIS_DSP_DIR='%s'\n\r",
           (const char*)LLAMA_CMSIS_DSP_DIR_STR);
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float r = 0.0f;
    arm_dot_prod_f32(a, b, 4, &r);
    long ri = (long)(r + (r >= 0.0f ? 0.5f : -0.5f));
    printf("CMSIS-DSP probe: arm_dot_prod_f32=%ld\n\r", ri);
  }
#else
  printf("CMSIS-DSP probe: arm_math.h not found (set CMSIS_DSP_DIR)\n\r");
#endif
#endif

  const char* build_mode = "Debug";
#ifdef NDEBUG
  build_mode = "Release";
#endif
  const char* optimize_flag = "no __OPTIMIZE__";
#ifdef __OPTIMIZE__
  optimize_flag = "__OPTIMIZE__";
#endif
  const char* optimize_size_flag = "";
#ifdef __OPTIMIZE_SIZE__
  optimize_size_flag = ", __OPTIMIZE_SIZE__";
#endif

  printf("Build mode: %s (%s%s)\n\r", build_mode, optimize_flag, optimize_size_flag);

#if defined(LLAMA_USE_CMSIS_DSP) && (LLAMA_USE_CMSIS_DSP)
  {
    const char* cmsis_mode = "minimal";
#if defined(LLAMA_CMSIS_DSP_FULL) && (LLAMA_CMSIS_DSP_FULL)
    cmsis_mode = "full";
#endif
    printf("CMSIS-DSP: enabled (%s)\n\r", cmsis_mode);
  }
#else
  printf("CMSIS-DSP: disabled\n\r");
#endif

  printf("Clock tree: SYSCLK=%lu Hz HCLK=%lu Hz\n\r",
         (unsigned long)HAL_RCC_GetSysClockFreq(),
         (unsigned long)HAL_RCC_GetHCLKFreq());
  printf("Clock tree: PCLK1=%lu Hz PCLK2=%lu Hz D1PCLK1=%lu Hz D3PCLK1=%lu Hz\n\r",
         (unsigned long)HAL_RCC_GetPCLK1Freq(),
         (unsigned long)HAL_RCC_GetPCLK2Freq(),
         (unsigned long)HAL_RCCEx_GetD1PCLK1Freq(),
         (unsigned long)HAL_RCCEx_GetD3PCLK1Freq());

  const uint8_t *weights = model_weights_data();
  const size_t weight_size = model_weights_size();

  if (!g_startup_banner_printed)
  {
    // One-time banner + memory microbench (helpful when tuning cache/clock).
    printf("Executing on  STM32H7A3ZI !\n\r");
    memory_bench_startup_once(weights, weight_size);
    printf("Initializing TinyStories model...\n\r");
    g_startup_banner_printed = 1;
  }

  printf("[cache] I=%lu D=%lu\n\r",
         (unsigned long)((SCB->CCR & SCB_CCR_IC_Msk) ? 1U : 0U),
         (unsigned long)((SCB->CCR & SCB_CCR_DC_Msk) ? 1U : 0U));

  // Build the Transformer directly from the embedded weight blob.
  // The implementation is expected to treat weights as read-only, memory-mapped
  // Flash and never memcpy the full checkpoint into RAM.
  int init_status = llama_init_from_flash(&g_transformer, weights, weight_size);
  if (init_status != 0)
  {
    printf("llama_init_from_flash failed: %d\n\r", init_status);
    Error_Handler();
  }

  printf("Model loaded (dim=%d, layers=%d, heads=%d, vocab=%d).\n\r",
         g_transformer.config.dim,
         g_transformer.config.n_layers,
         g_transformer.config.n_heads,
         g_transformer.config.vocab_size);

#if UART_PROBE_DEBUG
  uart_rx_probe_once();
#endif

  // Tokenizer is also embedded as a blob; we initialize from that buffer.
  int tok_status = tokenizer_init_from_blob(&g_tokenizer, tok512_data(), tok512_size(), g_transformer.config.vocab_size);
  if (tok_status != 0)
  {
    printf("tokenizer_init_from_blob failed: %d\n\r", tok_status);
    Error_Handler();
  }

  // Default sampling hyperparameters (can be tweaked later).
  sampler_init(&g_sampler, g_transformer.config.vocab_size, g_temperature, g_topp, 1);

  // Reset state so the first App_Run() starts cleanly.
  llama_reset_state(&g_transformer);
  g_llm_token = 1;
  g_llm_pos = 0;
  g_prev_token = 1;

  printf("\n\rType a prompt and press Enter:\n\r> ");

  BSP_LED_On(LED_GREEN);
  BSP_LED_On(LED_YELLOW);
  BSP_LED_On(LED_RED);
}

void App_Run(void)
{
#if UART_PROBE_DEBUG
  static uint32_t last_probe = 0;
  uint32_t now = HAL_GetTick();
  if ((now - last_probe) > 2000U)
  {
    last_probe = now;
    uart_rx_probe_once();
    printf("> ");
  }
#endif

  // Blocking UART line input.
  // read_line() handles CR/LF, backspace, and filters non-printable bytes.
  char prompt[g_prompt_max_chars];
  int n = read_line(prompt, (int)sizeof(prompt));
  if (n < 0)
  {
    return;
  }

  strip_legacy_prompt_params(prompt);

  const char* prompt_text = prompt;
  int prompt_len = (int)strlen(prompt_text);
  uint32_t t_tok0 = HAL_GetTick();

  // Each prompt is a fresh generation: clear KV-cache and rewind token/pos.
  llama_reset_state(&g_transformer);
  g_llm_token = 1;
  g_llm_pos = 0;
  g_prev_token = 1;

  unsigned long long seed = g_seed_override;
  if (seed == 0)
  {
    // Not cryptographic; just a reasonably varied seed from ticks/cycle counter/UID.
    seed = default_rng_seed_time_like();
  }
  sampler_init(&g_sampler, g_transformer.config.vocab_size, g_temperature, g_topp, seed);

  int steps = g_story_steps_default;
  if (steps <= 0 || steps > g_transformer.config.seq_len) steps = g_transformer.config.seq_len;

  int prompt_tokens[g_prompt_max_tokens];
  int num_prompt_tokens = 0;
  if (prompt_len == 0)
  {
    // Empty prompt: start from BOS.
    prompt_tokens[0] = 1;
    num_prompt_tokens = 1;
  }
  else
  {
    printf("[tokenize] encoding prompt...\n\r");
    // Minimal BPE encoder (inspired by run.c) that stays within fixed buffers.
    encode_prompt(&g_tokenizer, prompt_text, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1)
    {
      const uint32_t t_tok_ms = HAL_GetTick() - t_tok0;
      printf("[tokenize] failed in %lums\n\r", (unsigned long)t_tok_ms);
      printf("(prompt encoding failed)\n\r> ");
      return;
    }
  }

  printf("\n\r--- Story Beginning ---\n\r");

  uint32_t t_start_ms = HAL_GetTick();
  uint32_t t_compute_ms = 0;
  uint32_t t_print_ms = 0;
  int produced = 0;

  int token = prompt_tokens[0];
  int pos = 0;
  while (pos < steps)
  {
    uint32_t t0 = HAL_GetTick();
    // Forward pass for one position. This is the hot path.
    float *logits = llama_transformer_forward(&g_transformer, token, pos);

    int next;
    if (pos < num_prompt_tokens - 1)
    {
      // While consuming the prompt, force the next prompt token.
      next = prompt_tokens[pos + 1];
    }
    else
    {
      // After the prompt, sample from logits.
      next = sampler_sample(&g_sampler, logits);
    }
    t_compute_ms += (HAL_GetTick() - t0);
    pos++;

    if (next == 1)
    {
      // BOS (=1) is used as an end-of-sequence delimiter for these checkpoints.
      break;
    }

    const char* piece = tokenizer_decode(&g_tokenizer, token, next);
    uint32_t t1 = HAL_GetTick();
    // "Safe" print skips non-printable/raw byte tokens.
    tokenizer_safe_printf(piece);
    // Add a newline after each token to make them easier to inspect for debugging
    // printf("\n\r");
    t_print_ms += (HAL_GetTick() - t1);
    token = next;
    produced++;
  }

  uint32_t t_total_ms = HAL_GetTick() - t_start_ms;

  printf("\n\r--- Story End ---\n\r\n\r ");

  if (produced > 0)
  {
    unsigned long tok_s_x100 = 0;
    if (t_total_ms > 0)
    {
      tok_s_x100 = (unsigned long)((unsigned long long)produced * 100000ULL / (unsigned long long)t_total_ms);
    }
    // Rough end-to-end throughput (includes compute + UART print time).
    printf("[perf] tokens=%d total=%lums compute=%lums print=%lums tok/s=%lu.%02lu\n\r",
           produced,
           (unsigned long)t_total_ms,
           (unsigned long)t_compute_ms,
           (unsigned long)t_print_ms,
           tok_s_x100 / 100UL,
           tok_s_x100 % 100UL);
  }

  // Report how many tokens the MCU observed overall (prompt + generated).
  /*
  int total_tokens = num_prompt_tokens + produced;
  printf("[perf] total tokens=%d (prompt=%d + generated=%d)\n\r",
         total_tokens,
         num_prompt_tokens,
         produced);
  */

  printf("\n\r> ");

  BSP_LED_Toggle(LED_GREEN);
  BSP_LED_Toggle(LED_YELLOW);
  BSP_LED_Toggle(LED_RED);
}

// ----------------------------------------------------------------------------
// UART probe/debug
// ----------------------------------------------------------------------------

static void __attribute__((unused)) uart_rx_probe_once(void)
{
  uint32_t isr = USART3->ISR;
  uint32_t cr1 = USART3->CR1;
  uint32_t cr3 = USART3->CR3;
  uint32_t brr = USART3->BRR;

  uint32_t gpiod_moder = GPIOD->MODER;
  uint32_t gpiod_afrh = GPIOD->AFR[1];

  unsigned pd8_mode = (unsigned)((gpiod_moder >> (8U * 2U)) & 0x3U);
  unsigned pd9_mode = (unsigned)((gpiod_moder >> (9U * 2U)) & 0x3U);
  unsigned pd8_af = (unsigned)((gpiod_afrh >> ((8U - 8U) * 4U)) & 0xFU);
  unsigned pd9_af = (unsigned)((gpiod_afrh >> ((9U - 8U) * 4U)) & 0xFU);

  printf("\n\r[USART3] ISR=0x%08lX CR1=0x%08lX CR3=0x%08lX BRR=0x%08lX\n\r",
    (unsigned long)isr, (unsigned long)cr1, (unsigned long)cr3, (unsigned long)brr);
  printf("[GPIOD] MODER=0x%08lX AFRH=0x%08lX (PD8 mode=%u af=%u, PD9 mode=%u af=%u)\n\r",
    (unsigned long)gpiod_moder, (unsigned long)gpiod_afrh,
    pd8_mode, pd8_af, pd9_mode, pd9_af);

  printf("[USART3 flags] RXNE=%lu ORE=%lu FE=%lu NE=%lu PE=%lu\n\r",
    (unsigned long)((isr & USART_ISR_RXNE_RXFNE) ? 1U : 0U),
    (unsigned long)((isr & USART_ISR_ORE) ? 1U : 0U),
    (unsigned long)((isr & USART_ISR_FE) ? 1U : 0U),
    (unsigned long)((isr & USART_ISR_NE) ? 1U : 0U),
    (unsigned long)((isr & USART_ISR_PE) ? 1U : 0U));
}

static int cmp_tokidx(const void* a, const void* b)
{
  const TokIdx* ta = (const TokIdx*)a;
  const TokIdx* tb = (const TokIdx*)b;
  return strcmp(ta->str, tb->str);
}

static int str_lookup(const char* str, TokIdx* sorted_vocab, int vocab_size)
{
  // Binary search in a sorted (string,id) vocab index.
  TokIdx key;
  key.str = str;
  TokIdx* res = (TokIdx*)bsearch(&key, sorted_vocab, (unsigned int)vocab_size, sizeof(TokIdx), cmp_tokidx);
  return res != NULL ? res->id : -1;
}

static TokIdx* get_sorted_vocab(const Tokenizer* t)
{
  if (!t) return NULL;
  if (s_sorted_vocab_built) return s_sorted_vocab_axis;

  // Copy vocab strings to AXI SRAM and build a sorted index once.
  // This keeps prompt encoding deterministic and avoids repeated flash reads.
  for (int i = 0; i < t->vocab_size; i++)
  {
    uint16_t len = t->vocab_lens ? t->vocab_lens[i] : 0;
    if (len >= sizeof(s_vocab_storage_axis[i])) len = sizeof(s_vocab_storage_axis[i]) - 1;
    memcpy(s_vocab_storage_axis[i], t->vocab[i], len);
    s_vocab_storage_axis[i][len] = '\0';
    s_sorted_vocab_axis[i].str = s_vocab_storage_axis[i];
    s_sorted_vocab_axis[i].id = i;
  }
  qsort(s_sorted_vocab_axis, (unsigned int)t->vocab_size, sizeof(TokIdx), cmp_tokidx);
  s_sorted_vocab_built = 1;
  return s_sorted_vocab_axis;
}

static void encode_prompt(const Tokenizer* t, const char* text, int* tokens, int* n_tokens)
{
  // Minimal SentencePiece-like BPE encoder.
  // Based on the reference implementation in run.c, but adapted to:
  // - avoid dynamic allocation
  // - operate within fixed buffers
  // - cap token count for MCU safety
  TokIdx* sorted_vocab = get_sorted_vocab(t);
  *n_tokens = 0;

  // BOS
  tokens[(*n_tokens)++] = 1;

  if (text && text[0] != '\0')
  {
    // SentencePiece "dummy prefix" token.
    int dummy_prefix = str_lookup(" ", sorted_vocab, t->vocab_size);
    if (dummy_prefix != -1)
    {
      tokens[(*n_tokens)++] = dummy_prefix;
    }
  }

  char str_buffer[512];
  size_t str_len = 0;

  for (const char* c = text; c && *c != '\0'; c++)
  {
    // UTF-8 byte processing (same basic approach as run.c).
    if (((unsigned char)(*c) & 0xC0) != 0x80)
    {
      str_len = 0;
    }

    if (str_len + 2 >= sizeof(str_buffer))
    {
      str_len = 0;
    }

    str_buffer[str_len++] = *c;
    str_buffer[str_len] = '\0';

    if (((unsigned char)(*(c + 1)) & 0xC0) == 0x80 && str_len < 4)
    {
      continue;
    }

    int id = str_lookup(str_buffer, sorted_vocab, t->vocab_size);
    if (id != -1)
    {
      tokens[(*n_tokens)++] = id;
    }
    else
    {
      // Byte-fallback encoding: map each byte to a token.
      for (size_t i = 0; i < str_len; i++)
      {
        tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
      }
    }

    if (*n_tokens >= g_prompt_max_tokens - 1)
    {
      break;
    }
  }

  while (1)
  {
    // Repeatedly merge the best adjacent pair using vocab_scores (SentencePiece-style BPE).
    float best_score = -1e10f;
    int best_id = -1;
    int best_idx = -1;
    for (int i = 0; i < (*n_tokens - 1); i++)
    {
      char cat[512];
      char a[256];
      char b[256];
      int ta = tokens[i];
      int tb = tokens[i + 1];
      uint16_t la = (ta >= 0 && ta < t->vocab_size && t->vocab_lens) ? t->vocab_lens[ta] : 0;
      uint16_t lb = (tb >= 0 && tb < t->vocab_size && t->vocab_lens) ? t->vocab_lens[tb] : 0;
      if (la >= sizeof(a)) la = sizeof(a) - 1;
      if (lb >= sizeof(b)) lb = sizeof(b) - 1;
      if (ta >= 0 && ta < t->vocab_size) memcpy(a, t->vocab[ta], la);
      a[la] = '\0';
      if (tb >= 0 && tb < t->vocab_size) memcpy(b, t->vocab[tb], lb);
      b[lb] = '\0';
      snprintf(cat, sizeof(cat), "%s%s", a, b);

      int id = str_lookup(cat, sorted_vocab, t->vocab_size);
      if (id != -1)
      {
        float score = t->vocab_scores[id];
        if (score > best_score)
        {
          best_score = score;
          best_id = id;
          best_idx = i;
        }
      }
    }

    if (best_idx == -1)
    {
      break;
    }

    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < (*n_tokens - 1); i++)
    {
      tokens[i] = tokens[i + 1];
    }
    (*n_tokens)--;
  }
}

static int read_line(char* buf, int buf_len)
{
  // Line editor over getchar()/putchar() UART retarget.
  // Handles CR/LF, backspace, and filters noisy bytes.
  if (!buf || buf_len <= 1) return -1;
  int n = 0;
  unsigned int err_print_throttle = 0;
  static int s_ignore_next_lf = 0;
  while (1)
  {
    int c = getchar();
    if (c == -1) continue;
    if (c == -2)
    {
      if ((err_print_throttle++ & 0x3FF) == 0)
      {
        printf("\n\r[uart rx error]\n\r> ");
      }
      continue;
    }
    if (c < 0) continue;

    if (s_ignore_next_lf && c == '\n')
    {
      s_ignore_next_lf = 0;
      continue;
    }
    s_ignore_next_lf = 0;

    if ((c & 0xFF) == 0xFF || (c & 0xFF) == 0x00)
    {
      continue;
    }

#if UART_INPUT_DEBUG
    printf("\n\r[rx 0x%02X] ", (unsigned)(c & 0xFF));
#endif

    if (c == 0x03 || c == 0x04)
    {
      buf[0] = '\0';
      printf("\n\r");
      return 0;
    }

    if (c == '\r' || c == '\n')
    {
      if (c == '\r')
      {
        s_ignore_next_lf = 1;
      }

      buf[n] = '\0';
      printf("\n\r");
      return n;
    }

    if (c == 0x7F || c == 0x08)
    {
      if (n > 0)
      {
        n--;
        printf("\b \b");
      }
      continue;
    }

    if (c == '\t') c = ' ';
    if (c < 0x20 || c > 0x7E)
    {
      continue;
    }

    if (n < buf_len - 1)
    {
      buf[n++] = (char)c;
      putchar(c);
    }
  }
}

static void strip_legacy_prompt_params(char* line)
{
  // Backward compatibility: historically prompts could include "|" parameters.
  // We now treat anything after '|' as metadata and strip it.
  if (!line) return;
  char* pipe = strchr(line, '|');
  if (pipe)
  {
    *pipe = '\0';
  }

  size_t n = strlen(line);
  while (n > 0)
  {
    char c = line[n - 1];
    if (c == ' ' || c == '\t')
    {
      line[n - 1] = '\0';
      n--;
      continue;
    }
    break;
  }

  char* s = line;
  while (*s == ' ' || *s == '\t') s++;
  if (s != line)
  {
    memmove(line, s, strlen(s) + 1);
  }
}

static void enable_cycle_counter_once(void)
{
  // Enable DWT->CYCCNT if available (H7 has it).
  if ((CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) == 0)
  {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  }
  if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0)
  {
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  }
}

static unsigned long long mix_seed(unsigned long long x)
{
  // Xorshift* mixing (fast, decent diffusion for a seed).
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  return x * 0x2545F4914F6CDD1Dull;
}

static unsigned long long default_rng_seed_time_like(void)
{
  // Seed sampler RNG using a few readily available jitter/identity sources.
  // (Not intended for security.)
  unsigned long long seed = (unsigned long long)(HAL_GetTick() / 1000U);
  if (seed == 0) seed = 1;

  enable_cycle_counter_once();
  seed ^= ((unsigned long long)HAL_GetTick() << 32);
  seed ^= (unsigned long long)SysTick->VAL;
  seed ^= ((unsigned long long)DWT->CYCCNT << 1);
  seed ^= (unsigned long long)HAL_GetUIDw0();
  seed ^= ((unsigned long long)HAL_GetUIDw1() << 21);
  seed ^= ((unsigned long long)HAL_GetUIDw2() << 42);

  seed = mix_seed(seed);
  if (seed == 0) seed = 1;
  return seed;
}

static int dwt_cycle_counter_init(void)
{
  // Initialize DWT cycle counter; used by memory_bench_startup_once().
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
#if defined(DWT_LAR)
  DWT->LAR = 0xC5ACCE55;
#endif
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  return (DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) ? 0 : -1;
}

static inline uint32_t dwt_cycles(void)
{
  return DWT->CYCCNT;
}

static inline void bench_barrier(void)
{
  __DSB();
  __ISB();
}

static inline int dcache_enabled(void)
{
  return (SCB->CCR & SCB_CCR_DC_Msk) ? 1 : 0;
}

static inline void dcache_clean_invalidate_all_if_enabled(void)
{
  if (dcache_enabled())
  {
    SCB_CleanInvalidateDCache();
    bench_barrier();
  }
}

static void print_mbps(uint32_t cycles, uint32_t bytes, uint32_t hz)
{
  if (cycles == 0 || bytes == 0 || hz == 0)
  {
    printf("n/a");
    return;
  }
  uint64_t num = (uint64_t)bytes * (uint64_t)hz * 100ULL;
  uint64_t den = (uint64_t)cycles * 1000000ULL;
  uint64_t mbps_x100 = (den == 0) ? 0 : (num / den);
  printf("%lu.%02lu", (unsigned long)(mbps_x100 / 100ULL), (unsigned long)(mbps_x100 % 100ULL));
}

static void memory_bench_startup_once(const uint8_t* flash_ptr, size_t flash_len)
{
  // Simple memory throughput microbenchmarks to guide optimization.
  // Measures sequential and random access for:
  // - AXI SRAM (read/write/copy)
  // - memory-mapped Flash (read, Flash->AXI copy)
  // Runs in cached mode and (optionally) with D-cache temporarily disabled to
  // visualize the cost of uncached Flash reads.
  static int s_ran = 0;
  if (s_ran) return;
  s_ran = 1;

  if (dwt_cycle_counter_init() != 0)
  {
    printf("[mem-bench] DWT CYCCNT unavailable\n\r");
    return;
  }

  const uint32_t hz = HAL_RCC_GetHCLKFreq();
  const uint32_t bench_bytes = 48U * 1024U;
  const uint32_t bench_words = bench_bytes / 4U;

  // Allocate a 2x buffer in AXI SRAM for copy tests.
  __attribute__((section(".axisram"), aligned(32))) static uint32_t s_axi_buf32[2U * (48U * 1024U / 4U)];
  uint32_t* axi_src32 = &s_axi_buf32[0];
  uint32_t* axi_dst32 = &s_axi_buf32[bench_words];
  uint8_t* axi_dst = (uint8_t*)axi_dst32;

  const uint8_t* flash_src = flash_ptr;
  uint32_t flash_bytes = bench_bytes;
  if (!flash_src || flash_len == 0)
  {
    // If weights aren't available (shouldn't happen), use a small fallback.
    static const uint8_t s_flash_fallback[512] = { 1, 2, 3, 4 };
    flash_src = s_flash_fallback;
    flash_bytes = (uint32_t)sizeof(s_flash_fallback);
  }
  else if (flash_len < (size_t)flash_bytes)
  {
    flash_bytes = (uint32_t)flash_len;
  }

  const uintptr_t flash_base = (uintptr_t)flash_src;
  const uintptr_t flash_aligned = (flash_base + 3U) & ~(uintptr_t)3U;
  uint32_t flash_words = 0;
  if (flash_bytes > (uint32_t)(flash_aligned - flash_base))
  {
    flash_words = (flash_bytes - (uint32_t)(flash_aligned - flash_base)) / 4U;
  }
  const uint32_t* flash32 = (const uint32_t*)flash_aligned;

  for (uint32_t i = 0; i < bench_words; ++i)
  {
    axi_src32[i] = (uint32_t)(i * 2654435761UL) ^ 0x13579BDFUL;
    axi_dst32[i] = 0;
  }

  printf("\n\r[mem-bench] caches: I=%lu D=%lu, HCLK=%lu Hz\n\r",
         (unsigned long)((SCB->CCR & SCB_CCR_IC_Msk) ? 1U : 0U),
         (unsigned long)((SCB->CCR & SCB_CCR_DC_Msk) ? 1U : 0U),
         (unsigned long)hz);

  const uint32_t words = bench_words;

  printf("[mem-bench] mode=cached (invalidate between subtests)\n\r\n\r");

  dcache_clean_invalidate_all_if_enabled();
  uint32_t t0 = dwt_cycles();
  for (uint32_t i = 0; i < words; ++i)
  {
    axi_dst32[i] = (uint32_t)(i * 2654435761UL) ^ 0xA5A5A5A5UL;
  }
  bench_barrier();
  uint32_t t1 = dwt_cycles();
  uint32_t axi_write_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  uint32_t sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < words; ++i)
  {
    sum += axi_dst32[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink = sum;
  uint32_t axi_read_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  uint32_t * __restrict copy_dst32 = axi_dst32;
  const uint32_t * __restrict copy_src32 = axi_src32;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < words; ++i)
  {
    copy_dst32[i] = copy_src32[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  uint32_t axi_copy_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < flash_words; ++i)
  {
    sum += flash32[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink ^= sum;
  uint32_t flash_read_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < flash_words; ++i)
  {
    axi_dst32[i] = flash32[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  uint32_t flash_to_axi_cycles = (t1 - t0);
  printf("[mem-bench] cached 32-bit loops\n\r");
  printf("[mem-bench] AXI write: %lu cyc (%lu B, ", (unsigned long)axi_write_cycles, (unsigned long)bench_bytes);
  print_mbps(axi_write_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] AXI read : %lu cyc (%lu B, ", (unsigned long)axi_read_cycles, (unsigned long)bench_bytes);
  print_mbps(axi_read_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] AXI copy : %lu cyc (%lu B, ", (unsigned long)axi_copy_cycles, (unsigned long)bench_bytes);
  print_mbps(axi_copy_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] Flash rd : %lu cyc (%lu B, ", (unsigned long)flash_read_cycles, (unsigned long)(flash_words * 4U));
  print_mbps(flash_read_cycles, flash_words * 4U, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] Flash->AXI: %lu cyc (%lu B, ", (unsigned long)flash_to_axi_cycles, (unsigned long)(flash_words * 4U));
  print_mbps(flash_to_axi_cycles, flash_words * 4U, hz);
  printf(" MB/s)\n\r");

  printf("\n\r[mem-bench] cached 8-bit loops\n\r");

  dcache_clean_invalidate_all_if_enabled();
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < bench_bytes; ++i)
  {
    axi_dst[i] = (uint8_t)(i ^ 0x33U);
  }
  bench_barrier();
  t1 = dwt_cycles();
  uint32_t axi_write_byte_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < bench_bytes; ++i)
  {
    sum += axi_dst[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink ^= sum;
  uint32_t axi_read_byte_cycles = (t1 - t0);

  dcache_clean_invalidate_all_if_enabled();
  sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < bench_bytes; ++i)
  {
    sum += flash_src[i];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink ^= sum;
  uint32_t flash_read_byte_cycles = (t1 - t0);

  printf("[mem-bench] AXI write (8-bit): %lu cyc (%lu B, ", (unsigned long)axi_write_byte_cycles, (unsigned long)bench_bytes);
  print_mbps(axi_write_byte_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] AXI read  (8-bit): %lu cyc (%lu B, ", (unsigned long)axi_read_byte_cycles, (unsigned long)bench_bytes);
  print_mbps(axi_read_byte_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] Flash rd  (8-bit): %lu cyc (%lu B, ", (unsigned long)flash_read_byte_cycles, (unsigned long)bench_bytes);
  print_mbps(flash_read_byte_cycles, bench_bytes, hz);
  printf(" MB/s)\n\r");

  printf("\n\r");

  const int dcache_was_enabled = dcache_enabled();
  if (dcache_was_enabled)
  {
    printf("[mem-bench] mode=uncached (D-cache disabled temporarily)\n\r");
    printf("\n\r[mem-bench] uncached 32-bit loops\n\r");
    SCB_CleanInvalidateDCache();
    bench_barrier();
    SCB_DisableDCache();
    bench_barrier();

    t0 = dwt_cycles();
    for (uint32_t i = 0; i < words; ++i)
    {
      axi_dst32[i] = (uint32_t)(i * 2654435761UL) ^ 0x5A5A5A5AUL;
    }
    bench_barrier();
    t1 = dwt_cycles();
    uint32_t axi_write_uncached = (t1 - t0);

    sum = 0;
    t0 = dwt_cycles();
    for (uint32_t i = 0; i < words; ++i)
    {
      sum += axi_dst32[i];
    }
    bench_barrier();
    t1 = dwt_cycles();
    g_mem_bench_sink ^= sum;
    uint32_t axi_read_uncached = (t1 - t0);

    sum = 0;
    t0 = dwt_cycles();
    for (uint32_t i = 0; i < flash_words; ++i)
    {
      sum += flash32[i];
    }
    bench_barrier();
    t1 = dwt_cycles();
    g_mem_bench_sink ^= sum;
    uint32_t flash_read_uncached = (t1 - t0);

    t0 = dwt_cycles();
    for (uint32_t i = 0; i < flash_words; ++i)
    {
      axi_dst32[i] = flash32[i];
    }
    bench_barrier();
    t1 = dwt_cycles();
    uint32_t flash_to_axi_uncached = (t1 - t0);

    bench_barrier();
    SCB_EnableDCache();
    SCB_CleanInvalidateDCache();
    bench_barrier();

    printf("[mem-bench] AXI write: %lu cyc (%lu B, ", (unsigned long)axi_write_uncached, (unsigned long)bench_bytes);
    print_mbps(axi_write_uncached, bench_bytes, hz);
    printf(" MB/s)\n\r");

    printf("[mem-bench] AXI read : %lu cyc (%lu B, ", (unsigned long)axi_read_uncached, (unsigned long)bench_bytes);
    print_mbps(axi_read_uncached, bench_bytes, hz);
    printf(" MB/s)\n\r");

    printf("[mem-bench] Flash rd : %lu cyc (%lu B, ", (unsigned long)flash_read_uncached, (unsigned long)(flash_words * 4U));
    print_mbps(flash_read_uncached, flash_words * 4U, hz);
    printf(" MB/s)\n\r");

    printf("[mem-bench] Flash->AXI: %lu cyc (%lu B, ", (unsigned long)flash_to_axi_uncached, (unsigned long)(flash_words * 4U));
    print_mbps(flash_to_axi_uncached, flash_words * 4U, hz);
    printf(" MB/s)\n\r");

    printf("\n\r[mem-bench] uncached 8-bit loops\n\r");

    t0 = dwt_cycles();
    for (uint32_t i = 0; i < bench_bytes; ++i)
    {
      axi_dst[i] = (uint8_t)(i ^ 0xC3U);
    }
    bench_barrier();
    t1 = dwt_cycles();
    uint32_t axi_write_byte_uncached = (t1 - t0);

    sum = 0;
    t0 = dwt_cycles();
    for (uint32_t i = 0; i < bench_bytes; ++i)
    {
      sum += axi_dst[i];
    }
    bench_barrier();
    t1 = dwt_cycles();
    g_mem_bench_sink ^= sum;
    uint32_t axi_read_byte_uncached = (t1 - t0);

    sum = 0;
    t0 = dwt_cycles();
    for (uint32_t i = 0; i < bench_bytes; ++i)
    {
      sum += flash_src[i];
    }
    bench_barrier();
    t1 = dwt_cycles();
    g_mem_bench_sink ^= sum;
    uint32_t flash_read_byte_uncached = (t1 - t0);

    printf("[mem-bench] AXI write (8-bit): %lu cyc (%lu B, ", (unsigned long)axi_write_byte_uncached, (unsigned long)bench_bytes);
    print_mbps(axi_write_byte_uncached, bench_bytes, hz);
    printf(" MB/s)\n\r");

    printf("[mem-bench] AXI read  (8-bit): %lu cyc (%lu B, ", (unsigned long)axi_read_byte_uncached, (unsigned long)bench_bytes);
    print_mbps(axi_read_byte_uncached, bench_bytes, hz);
    printf(" MB/s)\n\r");

    printf("[mem-bench] Flash rd  (8-bit): %lu cyc (%lu B, ", (unsigned long)flash_read_byte_uncached, (unsigned long)bench_bytes);
    print_mbps(flash_read_byte_uncached, bench_bytes, hz);
    printf(" MB/s)\n\r");

    printf("\n\r");
  }

  printf("[mem-bench] mode=random-access (stride pattern, uncached, 32-bit)\n\r");

  const uint32_t rand_count = 4096U;
  __attribute__((section(".axisram"))) static uint32_t s_rand_indices[4096];
  uint32_t rng = 12345U;
  for (uint32_t i = 0; i < rand_count; ++i)
  {
    rng = rng * 1103515245U + 12345U;
    s_rand_indices[i] = (rng >> 16) % words;
  }

  const int dcache_was_enabled_rand = dcache_enabled();
  if (dcache_was_enabled_rand)
  {
    SCB_CleanInvalidateDCache();
    bench_barrier();
    SCB_DisableDCache();
    bench_barrier();
  }

  sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < rand_count; ++i)
  {
    sum += axi_dst32[s_rand_indices[i]];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink ^= sum;
  uint32_t axi_rand_cycles = (t1 - t0);

  for (uint32_t i = 0; i < rand_count; ++i)
  {
    s_rand_indices[i] = (s_rand_indices[i] % flash_words);
  }
  sum = 0;
  t0 = dwt_cycles();
  for (uint32_t i = 0; i < rand_count; ++i)
  {
    sum += flash32[s_rand_indices[i]];
  }
  bench_barrier();
  t1 = dwt_cycles();
  g_mem_bench_sink ^= sum;
  uint32_t flash_rand_cycles = (t1 - t0);

  if (dcache_was_enabled_rand)
  {
    bench_barrier();
    SCB_EnableDCache();
    SCB_CleanInvalidateDCache();
    bench_barrier();
  }

  printf("[mem-bench] AXI random (32-bit): %lu cyc (%lu accesses, ", (unsigned long)axi_rand_cycles, (unsigned long)rand_count);
  print_mbps(axi_rand_cycles, rand_count * 4U, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] Flash random (32-bit): %lu cyc (%lu accesses, ", (unsigned long)flash_rand_cycles, (unsigned long)rand_count);
  print_mbps(flash_rand_cycles, rand_count * 4U, hz);
  printf(" MB/s)\n\r");

  printf("[mem-bench] Flash write: skipped (read-only memory-mapped)\n\r\n\r");
}
