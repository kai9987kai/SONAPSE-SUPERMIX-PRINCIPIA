/*
 * principia_cli.c - Command-line verifier & streaming inference runner for .prnc v1 models.
 */
#include "principia_rt.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.prnc>\n", argv[0]);
        return 2;
    }
    prnc_model_t model;
    prnc_status_t st = prnc_load_file(argv[1], &model);
    if (st != PRNC_OK) {
        fprintf(stderr, "Failed to load %s (err=%d)\n", argv[1], (int)st);
        return 1;
    }

    prnc_state_t state;
    if (prnc_init_state(&model, &state) != PRNC_OK) {
        prnc_free_model(&model);
        return 1;
    }

    float *x = (float *)calloc(model.input_dim, sizeof(float));
    float *logits = (float *)calloc(model.output_dim, sizeof(float));
    if (!x || !logits) {
        free(x); free(logits);
        prnc_free_state(&state);
        prnc_free_model(&model);
        return 1;
    }

    while (1) {
        uint32_t count = 0;
        for (uint32_t i = 0; i < model.input_dim; ++i) {
            if (scanf("%f", &x[i]) != 1) break;
            count++;
        }
        if (count == 0) break;
        if (count != model.input_dim) {
            fprintf(stderr, "Incomplete input vector (%u/%u)\n", count, model.input_dim);
            free(x); free(logits);
            prnc_free_state(&state);
            prnc_free_model(&model);
            return 3;
        }
        uint32_t action = 0;
        prnc_step(&model, &state, x, logits, &action);
        printf("%u", action);
        for (uint32_t o = 0; o < model.output_dim; ++o) {
            printf(" %.7g", logits[o]);
        }
        printf("\n");
    }

    free(x);
    free(logits);
    prnc_free_state(&state);
    prnc_free_model(&model);
    return 0;
}
