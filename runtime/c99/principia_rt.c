/*
 * principia_rt.c - Pure ISO C99 .prnc v1 loader, FIPS 180-4 SHA-256 verifier, and inference runtime.
 */
#include "principia_rt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- FIPS 180-4 SHA-256 ---------------- */
static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i] << 24) | ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) | (uint32_t)block[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_compute(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64];
    size_t idx = 0;
    while (idx + 64 <= len) {
        sha256_transform(state, data + idx);
        idx += 64;
    }
    size_t rem = len - idx;
    memset(buf, 0, sizeof(buf));
    if (rem > 0) memcpy(buf, data + idx, rem);
    buf[rem] = 0x80u;
    if (rem >= 56) {
        sha256_transform(state, buf);
        memset(buf, 0, sizeof(buf));
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) {
        buf[63 - i] = (uint8_t)((bitlen >> (8 * i)) & 0xffu);
    }
    sha256_transform(state, buf);
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = (uint8_t)((state[i] >> 24) & 0xffu);
        out[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xffu);
        out[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xffu);
        out[4 * i + 3] = (uint8_t)(state[i] & 0xffu);
    }
}

/* ---------------- Little-endian & IEEE-754 f16 helpers ---------------- */
static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static float decode_f16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x03ffu);
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(float));
    return f;
}

/* ---------------- Minimal bounded JSON header parser helpers ---------------- */
static const char *find_key_in_range(const char *start, const char *end, const char *key) {
    size_t klen = strlen(key);
    const char *p = start;
    while (p + klen + 3 < end) {
        if (*p == '"' && memcmp(p + 1, key, klen) == 0 && p[1 + klen] == '"') {
            const char *q = p + 2 + klen;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            if (q < end && *q == ':') {
                q++;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
                return q;
            }
        }
        p++;
    }
    return NULL;
}

static int parse_double_key(const char *start, const char *end, const char *key, double *out) {
    const char *v = find_key_in_range(start, end, key);
    if (!v) return 0;
    char *ep = NULL;
    double d = strtod(v, &ep);
    if (ep == v) return 0;
    *out = d;
    return 1;
}

static int parse_u32_key(const char *start, const char *end, const char *key, uint32_t *out) {
    double d = 0.0;
    if (!parse_double_key(start, end, key, &d)) return 0;
    if (d < 0.0 || d > (double)UINT32_MAX) return 0;
    *out = (uint32_t)(d + 0.5);
    return 1;
}

static int parse_string_key(const char *start, const char *end, const char *key, char *buf, size_t buflen) {
    const char *v = find_key_in_range(start, end, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t i = 0;
    while (v < end && *v != '"' && i + 1 < buflen) {
        buf[i++] = *v++;
    }
    buf[i] = '\0';
    return (*v == '"') ? 1 : 0;
}

static const char *find_matching_brace(const char *obj, const char *end) {
    int depth = 0;
    int in_str = 0;
    for (const char *p = obj; p < end; ++p) {
        if (*p == '"' && (p == obj || p[-1] != '\\')) in_str = !in_str;
        if (!in_str) {
            if (*p == '{') depth++;
            else if (*p == '}') {
                depth--;
                if (depth == 0) return p + 1;
            }
        }
    }
    return NULL;
}

static prnc_status_t decode_tensor_from_entry(
    const char *obj_s, const char *obj_e,
    const uint8_t *payload, size_t payload_len,
    size_t expected_count, uint32_t expected_rows,
    float **out_ptr
) {
    char dtype[16];
    uint32_t off = 0, nb = 0;
    if (!parse_string_key(obj_s, obj_e, "dtype", dtype, sizeof(dtype))) return PRNC_ERR_FORMAT;
    if (!parse_u32_key(obj_s, obj_e, "offset", &off) || !parse_u32_key(obj_s, obj_e, "nbytes", &nb)) {
        return PRNC_ERR_FORMAT;
    }
    if ((size_t)off + (size_t)nb > payload_len) return PRNC_ERR_FORMAT;

    float *arr = (float *)malloc(expected_count * sizeof(float));
    if (!arr) return PRNC_ERR_NOMEM;

    const uint8_t *raw = payload + off;
    if (strcmp(dtype, "f32") == 0) {
        if (nb != expected_count * 4u) { free(arr); return PRNC_ERR_FORMAT; }
        for (size_t i = 0; i < expected_count; ++i) {
            arr[i] = read_f32_le(raw + 4u * i);
        }
    } else if (strcmp(dtype, "i8") == 0 || strcmp(dtype, "i4") == 0) {
        uint32_t s_off = 0, s_nb = 0;
        if (!parse_u32_key(obj_s, obj_e, "scale_offset", &s_off) ||
            !parse_u32_key(obj_s, obj_e, "scale_nbytes", &s_nb)) {
            free(arr); return PRNC_ERR_FORMAT;
        }
        if ((size_t)s_off + (size_t)s_nb > payload_len || s_nb != expected_rows * 2u) {
            free(arr); return PRNC_ERR_FORMAT;
        }
        size_t cols = expected_count / expected_rows;
        const uint8_t *sraw = payload + s_off;
        if (strcmp(dtype, "i8") == 0) {
            if (nb != expected_count) { free(arr); return PRNC_ERR_FORMAT; }
            for (uint32_t r = 0; r < expected_rows; ++r) {
                float sc = decode_f16(read_u16_le(sraw + 2u * r));
                for (size_t c = 0; c < cols; ++c) {
                    size_t idx = (size_t)r * cols + c;
                    int8_t q = (int8_t)raw[idx];
                    arr[idx] = (float)q * sc;
                }
            }
        } else {
            size_t exp_nb = (expected_count + 1u) / 2u;
            if (nb != exp_nb) { free(arr); return PRNC_ERR_FORMAT; }
            for (uint32_t r = 0; r < expected_rows; ++r) {
                float sc = decode_f16(read_u16_le(sraw + 2u * r));
                for (size_t c = 0; c < cols; ++c) {
                    size_t idx = (size_t)r * cols + c;
                    uint8_t byte = raw[idx >> 1];
                    int nib = (idx & 1u) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
                    if (nib >= 8) nib -= 16;
                    arr[idx] = (float)nib * sc;
                }
            }
        }
    } else {
        free(arr);
        return PRNC_ERR_UNSUPPORTED;
    }

    for (size_t i = 0; i < expected_count; ++i) {
        if (!isfinite(arr[i])) { free(arr); return PRNC_ERR_FORMAT; }
    }
    *out_ptr = arr;
    return PRNC_OK;
}

prnc_status_t prnc_load_buffer(const uint8_t *buf, size_t len, prnc_model_t *m) {
    if (!buf || !m || len < 12u + 32u) return PRNC_ERR_FORMAT;
    memset(m, 0, sizeof(*m));
    if (buf[0] != 'P' || buf[1] != 'R' || buf[2] != 'N' || buf[3] != 'C') return PRNC_ERR_FORMAT;
    uint32_t ver = read_u32_le(buf + 4);
    uint32_t hlen = read_u32_le(buf + 8);
    if (ver != PRNC_VERSION) return PRNC_ERR_UNSUPPORTED;
    if (hlen == 0 || hlen > PRNC_MAX_HEADER) return PRNC_ERR_FORMAT;

    size_t pad = (4u - (hlen % 4u)) % 4u;
    size_t payload_start = 12u + (size_t)hlen + pad;
    if (payload_start + 32u > len) return PRNC_ERR_FORMAT;

    uint8_t digest[32];
    sha256_compute(buf, len - 32u, digest);
    if (memcmp(digest, buf + len - 32u, 32u) != 0) return PRNC_ERR_CHECKSUM;

    const char *hdr = (const char *)(buf + 12u);
    const char *hdr_end = hdr + hlen;
    const uint8_t *payload = buf + payload_start;
    size_t payload_len = (len - 32u) - payload_start;

    uint32_t declared_pb = 0;
    if (!parse_u32_key(hdr, hdr_end, "payload_bytes", &declared_pb) || (size_t)declared_pb != payload_len) {
        return PRNC_ERR_FORMAT;
    }

    const char *cfg_p = find_key_in_range(hdr, hdr_end, "config");
    if (!cfg_p || *cfg_p != '{') return PRNC_ERR_FORMAT;
    const char *cfg_end = find_matching_brace(cfg_p, hdr_end);
    if (!cfg_end) return PRNC_ERR_FORMAT;

    if (!parse_u32_key(cfg_p, cfg_end, "input_dim", &m->input_dim) ||
        !parse_u32_key(cfg_p, cfg_end, "hidden_dim", &m->hidden_dim) ||
        !parse_u32_key(cfg_p, cfg_end, "output_dim", &m->output_dim)) {
        return PRNC_ERR_FORMAT;
    }
    if (m->input_dim == 0 || m->hidden_dim == 0 || m->output_dim == 0 ||
        m->input_dim > PRNC_MAX_DIM || m->hidden_dim > PRNC_MAX_DIM || m->output_dim > PRNC_MAX_DIM) {
        return PRNC_ERR_FORMAT;
    }

    double tmp_d = 0.0;
    m->field_range = parse_double_key(cfg_p, cfg_end, "field_range", &tmp_d) ? (float)tmp_d : 0.65f;
    m->attractor_blend = parse_double_key(cfg_p, cfg_end, "attractor_blend", &tmp_d) ? (float)tmp_d : 0.25f;
    m->attractor_slots = 0;
    parse_u32_key(cfg_p, cfg_end, "attractor_slots", &m->attractor_slots);
    m->attractor_steps = 2;
    parse_u32_key(cfg_p, cfg_end, "attractor_steps", &m->attractor_steps);

    const char *tens_p = find_key_in_range(hdr, hdr_end, "tensors");
    if (!tens_p || *tens_p != '[') return PRNC_ERR_FORMAT;

    uint32_t D = m->input_dim, H = m->hidden_dim, O = m->output_dim;
    const char *cur = tens_p + 1;
    while (cur < hdr_end && *cur != ']') {
        if (*cur == '{') {
            const char *obj_e = find_matching_brace(cur, hdr_end);
            if (!obj_e) { prnc_free_model(m); return PRNC_ERR_FORMAT; }
            char name[32];
            if (!parse_string_key(cur, obj_e, "name", name, sizeof(name))) {
                prnc_free_model(m); return PRNC_ERR_FORMAT;
            }
            prnc_status_t st = PRNC_OK;
            if (strcmp(name, "W_in_w") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)H * D, H, &m->W_in_w);
            else if (strcmp(name, "W_in_b") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, H, 1, &m->W_in_b);
            else if (strcmp(name, "W_rec") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)H * H, H, &m->W_rec);
            else if (strcmp(name, "rec_bias") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, H, 1, &m->rec_bias);
            else if (strcmp(name, "alpha_dt") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, H, 1, &m->alpha_dt);
            else if (strcmp(name, "coords") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)H * 3u, H, &m->coords);
            else if (strcmp(name, "policy_w") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)O * H, O, &m->policy_w);
            else if (strcmp(name, "policy_b") == 0) st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, O, 1, &m->policy_b);
            else if (strcmp(name, "field_alpha") == 0) {
                float *fa = NULL;
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, 1, 1, &fa);
                if (st == PRNC_OK) { m->field_alpha = fa[0]; m->has_resonance = 1; free(fa); }
            } else if (strcmp(name, "att_beta") == 0) {
                float *ab = NULL;
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, 1, 1, &ab);
                if (st == PRNC_OK) { m->att_beta = ab[0]; free(ab); }
            } else if (strcmp(name, "att_keys") == 0 && m->attractor_slots > 0) {
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)m->attractor_slots * H, m->attractor_slots, &m->att_keys);
            } else if (strcmp(name, "att_vals") == 0 && m->attractor_slots > 0) {
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)m->attractor_slots * H, m->attractor_slots, &m->att_vals);
            } else if (strcmp(name, "att_proj_w") == 0) {
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, (size_t)H * H, H, &m->att_proj_w);
            } else if (strcmp(name, "att_proj_b") == 0) {
                st = decode_tensor_from_entry(cur, obj_e, payload, payload_len, H, 1, &m->att_proj_b);
            }
            if (st != PRNC_OK) { prnc_free_model(m); return st; }
            cur = obj_e;
        } else {
            cur++;
        }
    }

    if (!m->W_in_w || !m->W_in_b || !m->W_rec || !m->rec_bias || !m->alpha_dt || !m->coords || !m->policy_w || !m->policy_b) {
        prnc_free_model(m);
        return PRNC_ERR_FORMAT;
    }

    if (m->att_keys && m->att_vals && m->att_proj_w && m->att_proj_b && m->attractor_slots > 0) {
        m->has_attractor = 1;
    }

    /* Precompute spatial Gaussian kernel if resonance is active */
    if (m->has_resonance) {
        m->K_mat = (float *)malloc((size_t)H * H * sizeof(float));
        m->K_den = (float *)malloc((size_t)H * sizeof(float));
        if (!m->K_mat || !m->K_den) { prnc_free_model(m); return PRNC_ERR_NOMEM; }
        float r = (m->field_range > 1e-3f) ? m->field_range : 1e-3f;
        float inv2r2 = 1.0f / (2.0f * r * r);
        for (uint32_t i = 0; i < H; ++i) {
            float den = 1e-4f;
            float xi = m->coords[3u * i], yi = m->coords[3u * i + 1u], zi = m->coords[3u * i + 2u];
            for (uint32_t j = 0; j < H; ++j) {
                if (i == j) {
                    m->K_mat[(size_t)i * H + j] = 0.0f;
                } else {
                    float dx = xi - m->coords[3u * j];
                    float dy = yi - m->coords[3u * j + 1u];
                    float dz = zi - m->coords[3u * j + 2u];
                    float d2 = dx * dx + dy * dy + dz * dz;
                    float kv = expf(-d2 * inv2r2);
                    m->K_mat[(size_t)i * H + j] = kv;
                    den += fabsf(kv);
                }
            }
            m->K_den[i] = den;
        }
    }

    return PRNC_OK;
}

prnc_status_t prnc_load_file(const char *path, prnc_model_t *out_model) {
    if (!path || !out_model) return PRNC_ERR_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return PRNC_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PRNC_ERR_IO; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return PRNC_ERR_FORMAT; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return PRNC_ERR_NOMEM; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return PRNC_ERR_IO; }
    prnc_status_t st = prnc_load_buffer(buf, (size_t)sz, out_model);
    free(buf);
    return st;
}

void prnc_free_model(prnc_model_t *m) {
    if (!m) return;
    free(m->W_in_w); free(m->W_in_b); free(m->W_rec); free(m->rec_bias);
    free(m->alpha_dt); free(m->coords); free(m->policy_w); free(m->policy_b);
    free(m->K_mat); free(m->K_den);
    free(m->att_keys); free(m->att_vals); free(m->att_proj_w); free(m->att_proj_b);
    memset(m, 0, sizeof(*m));
}

prnc_status_t prnc_init_state(const prnc_model_t *m, prnc_state_t *s) {
    if (!m || !s) return PRNC_ERR_ARG;
    memset(s, 0, sizeof(*s));
    size_t H = m->hidden_dim;
    size_t S = m->attractor_slots > 0 ? m->attractor_slots : 1u;
    s->h = (float *)calloc(H, sizeof(float));
    s->tmp_drive = (float *)calloc(H, sizeof(float));
    s->tmp_field = (float *)calloc(H, sizeof(float));
    s->tmp_q = (float *)calloc(H, sizeof(float));
    s->tmp_sim = (float *)calloc(S, sizeof(float));
    s->tmp_rec = (float *)calloc(H, sizeof(float));
    if (!s->h || !s->tmp_drive || !s->tmp_field || !s->tmp_q || !s->tmp_sim || !s->tmp_rec) {
        prnc_free_state(s);
        return PRNC_ERR_NOMEM;
    }
    return PRNC_OK;
}

void prnc_free_state(prnc_state_t *s) {
    if (!s) return;
    free(s->h); free(s->tmp_drive); free(s->tmp_field);
    free(s->tmp_q); free(s->tmp_sim); free(s->tmp_rec);
    memset(s, 0, sizeof(*s));
}

prnc_status_t prnc_step(
    const prnc_model_t *m,
    prnc_state_t *s,
    const float *x,
    float *out_logits,
    uint32_t *out_action
) {
    if (!m || !s || !x || !out_logits) return PRNC_ERR_ARG;
    uint32_t H = m->hidden_dim, D = m->input_dim, O = m->output_dim;

    for (uint32_t i = 0; i < H; ++i) {
        float acc = m->W_in_b[i] + m->rec_bias[i];
        const float *w_in_row = m->W_in_w + (size_t)i * D;
        for (uint32_t d = 0; d < D; ++d) acc += w_in_row[d] * x[d];
        const float *w_rec_row = m->W_rec + (size_t)i * H;
        for (uint32_t j = 0; j < H; ++j) acc += w_rec_row[j] * s->h[j];
        if (m->has_resonance) {
            float fnum = 0.0f;
            const float *k_row = m->K_mat + (size_t)i * H;
            for (uint32_t j = 0; j < H; ++j) fnum += k_row[j] * s->h[j];
            acc += m->field_alpha * (fnum / m->K_den[i]);
        }
        s->tmp_drive[i] = acc;
    }

    for (uint32_t i = 0; i < H; ++i) {
        float a = m->alpha_dt[i];
        s->h[i] = (1.0f - a) * s->h[i] + a * tanhf(s->tmp_drive[i]);
    }

    if (m->has_attractor) {
        uint32_t S = m->attractor_slots;
        for (uint32_t st = 0; st < m->attractor_steps; ++st) {
            float qnorm = 0.0f;
            for (uint32_t i = 0; i < H; ++i) qnorm += s->h[i] * s->h[i];
            qnorm = sqrtf(qnorm) + 1e-8f;
            float max_sim = -1e30f;
            for (uint32_t k = 0; k < S; ++k) {
                const float *krow = m->att_keys + (size_t)k * H;
                float knorm = 0.0f, dot = 0.0f;
                for (uint32_t i = 0; i < H; ++i) {
                    knorm += krow[i] * krow[i];
                    dot += krow[i] * s->h[i];
                }
                knorm = sqrtf(knorm) + 1e-8f;
                float sim = dot / (knorm * qnorm);
                s->tmp_sim[k] = sim;
                if (sim > max_sim) max_sim = sim;
            }
            float sum_ex = 0.0f;
            for (uint32_t k = 0; k < S; ++k) {
                float ex = expf(m->att_beta * (s->tmp_sim[k] - max_sim));
                s->tmp_sim[k] = ex;
                sum_ex += ex;
            }
            for (uint32_t i = 0; i < H; ++i) s->tmp_rec[i] = 0.0f;
            for (uint32_t k = 0; k < S; ++k) {
                float w = s->tmp_sim[k] / sum_ex;
                const float *vrow = m->att_vals + (size_t)k * H;
                for (uint32_t i = 0; i < H; ++i) s->tmp_rec[i] += w * vrow[i];
            }
            float blend = m->attractor_blend;
            for (uint32_t i = 0; i < H; ++i) {
                float acc = m->att_proj_b[i];
                const float *prow = m->att_proj_w + (size_t)i * H;
                for (uint32_t j = 0; j < H; ++j) acc += prow[j] * s->tmp_rec[j];
                s->tmp_q[i] = (1.0f - blend) * s->h[i] + blend * tanhf(acc);
            }
            memcpy(s->h, s->tmp_q, (size_t)H * sizeof(float));
        }
    }

    uint32_t best_a = 0;
    float best_v = -1e30f;
    for (uint32_t o = 0; o < O; ++o) {
        float acc = m->policy_b[o];
        const float *pw = m->policy_w + (size_t)o * H;
        for (uint32_t i = 0; i < H; ++i) acc += pw[i] * s->h[i];
        out_logits[o] = acc;
        if (acc > best_v) { best_v = acc; best_a = o; }
    }
    if (out_action) *out_action = best_a;
    return PRNC_OK;
}
