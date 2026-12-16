/*
 * principia_rt.h - Zero-dependency pure ISO C99 inference runtime for .prnc v1 models.
 *
 * Part of SONAPSE-SUPERMIX-PRINCIPIA (MIT License).
 * Built with clean-room inspiration from kai9987kai/sonapse-pico-c99.
 */
#ifndef PRINCIPIA_RT_H
#define PRINCIPIA_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRNC_VERSION 1u
#define PRNC_MAX_HEADER 131072u
#define PRNC_MAX_DIM 65536u
#define PRNC_MAX_TENSORS 32

typedef enum {
    PRNC_OK = 0,
    PRNC_ERR_ARG = -1,
    PRNC_ERR_IO = -2,
    PRNC_ERR_FORMAT = -3,
    PRNC_ERR_CHECKSUM = -4,
    PRNC_ERR_UNSUPPORTED = -5,
    PRNC_ERR_NOMEM = -6
} prnc_status_t;

typedef struct {
    uint32_t input_dim;
    uint32_t hidden_dim;
    uint32_t output_dim;
    uint32_t attractor_slots;
    uint32_t attractor_steps;
    float field_range;
    float field_alpha;
    float attractor_blend;
    float att_beta;
    int has_resonance;
    int has_attractor;

    float *W_in_w;     /* [H, D] */
    float *W_in_b;     /* [H] */
    float *W_rec;      /* [H, H] */
    float *rec_bias;   /* [H] */
    float *alpha_dt;   /* [H] */
    float *coords;     /* [H, 3] */
    float *policy_w;   /* [O, H] */
    float *policy_b;   /* [O] */

    float *K_mat;      /* [H, H] precomputed field kernel */
    float *K_den;      /* [H] */

    float *att_keys;   /* [S, H] */
    float *att_vals;   /* [S, H] */
    float *att_proj_w; /* [H, H] */
    float *att_proj_b; /* [H] */
} prnc_model_t;

typedef struct {
    float *h;
    float *tmp_drive;
    float *tmp_field;
    float *tmp_q;
    float *tmp_sim;
    float *tmp_rec;
} prnc_state_t;

prnc_status_t prnc_load_file(const char *path, prnc_model_t *out_model);
prnc_status_t prnc_load_buffer(const uint8_t *buf, size_t len, prnc_model_t *out_model);
void prnc_free_model(prnc_model_t *model);

prnc_status_t prnc_init_state(const prnc_model_t *model, prnc_state_t *out_state);
void prnc_free_state(prnc_state_t *state);

prnc_status_t prnc_step(
    const prnc_model_t *model,
    prnc_state_t *state,
    const float *x,
    float *out_logits,
    uint32_t *out_action
);

#ifdef __cplusplus
}
#endif

#endif
