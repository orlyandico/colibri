/* ergo_cuchain.h -- Ergo's dense layers as frames on the CUDA chain (cuda_chain.h), included once by
 * ergo.c in a COLI_CUDA build before forward, which hands it a step of up to ERGO_CUDA_CHAIN_ROWS rows
 * (16: a decode token, a speculative verify) first.
 *
 * With the dense matrices on the card one coli_cuda_matmul at a time (dense_to_gpu), a decode token made
 * five host round trips a layer (q/k/v, o, the router, the shared expert's two), with the norms, the
 * residual gates and the next layer's router guess on the CPU between them: about 97 of a token's 621 ms
 * on an RTX PRO 4000 beside 524 for the routed experts (ERGO_PROF). Here the residual stream stays on the
 * card from layer to layer and the host takes part twice a layer:
 *   device, frame A(l): the FFN of layer l - 1 joins the stream (the routed sum the host sent plus the
 *     shared expert under its norm, or the dense MLP's output; the post-FFN norm and the residual gate),
 *     then layer l's input norm and q/k/v, down to the host; waited for;
 *   host: the q and k norms, RoPE and the attention over the host's KV cache (attention_core), the heads'
 *     output up;
 *   device, frame B(l): o, the post-attention norm and residual gate, the FFN norm; for the dense layer its
 *     MLP, on to A(l + 1) without a wait; for a MoE layer the router's logits and the normed rows down,
 *     with the next MoE layer's logits over this residual for the read-ahead (prefetch_next); waited for;
 *   device, frame S(l), not waited for: the shared expert, beside the host's routed experts;
 *   host: the routes, the routed experts (the CUDA expert tier's share and the CPU's), their weighted sum up.
 * The last frame joins the last FFN and runs the final norm and the head, the logits down.
 *
 * The host's KV cache stays the only one, so a step the chain does not take (a prompt block, whose rows
 * the per-matrix path's GEMMs share; ERGO_TRACE) runs on the CPU path as before, on the same state. The
 * norms' sums are the device's (a tree in float, not the CPU's double), so the logits are not the CPU
 * path's bits. A frame that fails stops the engine, as a dense matmul does once the host copies are
 * dropped: a sliding layer's ring has already taken the step's rows, so the step cannot be run again.
 * ERGO_CUDA_CHAIN=0: off. */
#ifndef ERGO_CUCHAIN_H
#define ERGO_CUCHAIN_H
#include "cuda_chain.h"

enum { EC_IN, EC_PA, EC_FFN, EC_PF, EC_SN, EC_GAB, EC_GAR, EC_GFB, EC_GFR, EC_NW };   /* a layer's vectors in prm */

typedef struct {
    int ok, rows, qkv, qd, H;
    CcBuf *prm;                     /* every layer's norms and gate vectors, then the final norm */
    size_t o_final;
    CcBuf *h, *xn, *qk, *ctx, *t, *b, *su, *sh, *rs, *lg, *pf, *lo;            /* the device's */
    CcBuf *up_x, *up_ctx, *up_r;                                               /* host -> device */
    CcBuf *dn_qkv, *dn_xn, *dn_lg, *dn_pf, *dn_lo;                             /* device -> host */
    float *qkv_h, *ctx_h, *r_h, *xn_h, *lg_h, *pf_h;                          /* the host's working copies */
    int *sel; float *wt;
    unsigned long long steps, frames;
    double wait_ms;
    /* attention on the card (ERGO_CUDA_ATTN): each layer's K and V cache, head-major (a global layer's kv_cap rows,
     * a sliding one's ring), the q/k norm weights and inv_freq (wa), the sync's staging, the check's */
    int att, kv_cap, ring, chk;
    CcBuf **kc, **vc, *wa, *sk, *sv, *up_k, *up_v, *dn_k, *dn_v, *dn_ctx;
    double chk_max; unsigned long long chk_n;
} ErgoCc;
#define ECC_KV_CH 512   /* K/V rows a sync moves at a time */
static ErgoCc g_ecc;

static inline size_t ecc_w(int li, int k) { return ((size_t)li * EC_NW + (size_t)k) * (size_t)g_ecc.H; }

/* The chain, when every dense matrix and router is on the card and the backend has the ops; 0: the
 * per-matrix path stays. After dense_to_gpu, before the expert tier sizes itself from what is free. */
static int ecc_init(Model *m) {
    ErgoCc *E = &g_ecc;
    Cfg *c = &m->c;
    memset(E, 0, sizeof *E);
    const char *on = getenv("ERGO_CUDA_CHAIN");
    if (g_gpu != 1 || (on && *on == '0') || getenv("ERGO_TRACE")) return 0;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, V = c->vocab;
    const int qd = c->heads * c->head_dim, QKV = qd + 2 * c->kv_heads * c->head_dim;
    const char *why = NULL;
    int F = 0;
    for (int li = 0; li < L && !why; li++) {
        Layer *l = &m->L[li];
        if (!l->qkv.gt || !l->o.gt) why = "an attention matrix is not on the card";
        else if (c->moe[li] && (!l->sup.gt || !l->sdown.gt || !l->rdw.gt)) why = "a shared expert or a router is not on the card";
        else if (!c->moe[li] && (!l->up.gt || !l->down.gt)) why = "the dense layer's MLP is not on the card";
        const int f = c->moe[li] ? l->sup.O : l->up.O;
        if (f > F) F = f;
    }
    if (!why && !m->head.gt) why = "the head is not on the card";
    if (!why && !cc_available()) why = "this CUDA backend has no chain";
    if (!why && !cc_init(g_cu_dev)) why = "the chain did not start";
    if (!why && !(cc_ergo_ready() && cc_muse_ready())) why = "this CUDA backend's chain lacks Ergo's relu^2 or the residual gate";
    if (why) { fprintf(stderr, "[ergo] CUDA chain off: %s; the per-matrix path\n", why); return 0; }
    int R = env_int("ERGO_CUDA_CHAIN_ROWS", 16);
    if (R < 1) R = 1;
    if (R > 64) R = 64;
    E->rows = R; E->qkv = QKV; E->qd = qd; E->H = H;
    const size_t RH = (size_t)R * H * 4;
    const size_t nprm = (size_t)L * EC_NW * H + H;
    E->prm = cc_buf(nprm * 4, CC_DEV);
    E->h = cc_buf(RH, CC_DEV); E->xn = cc_buf(RH, CC_DEV); E->t = cc_buf(RH, CC_DEV); E->b = cc_buf(RH, CC_DEV);
    E->sh = cc_buf(RH, CC_DEV); E->rs = cc_buf(RH, CC_DEV);
    E->qk = cc_buf((size_t)R * QKV * 4, CC_DEV); E->ctx = cc_buf((size_t)R * qd * 4, CC_DEV);
    E->su = cc_buf((size_t)R * F * 4, CC_DEV);
    E->lg = cc_buf((size_t)R * NE * 4, CC_DEV); E->pf = cc_buf((size_t)NE * 4, CC_DEV);
    E->lo = cc_buf((size_t)R * V * 4, CC_DEV);
    E->up_x = cc_buf(RH, CC_UP); E->up_ctx = cc_buf((size_t)R * qd * 4, CC_UP); E->up_r = cc_buf(RH, CC_UP);
    E->dn_qkv = cc_buf((size_t)R * QKV * 4, CC_DOWN); E->dn_xn = cc_buf(RH, CC_DOWN);
    E->dn_lg = cc_buf((size_t)R * NE * 4, CC_DOWN); E->dn_pf = cc_buf((size_t)NE * 4, CC_DOWN);
    E->dn_lo = cc_buf((size_t)R * V * 4, CC_DOWN);
    CcBuf *all[] = {E->prm, E->h, E->xn, E->t, E->b, E->sh, E->rs, E->qk, E->ctx, E->su, E->lg, E->pf, E->lo,
                    E->up_x, E->up_ctx, E->up_r, E->dn_qkv, E->dn_xn, E->dn_lg, E->dn_pf, E->dn_lo};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++)
        if (!all[i]) { fprintf(stderr, "[ergo] CUDA chain off: its buffers did not fit; the per-matrix path\n"); return 0; }
    float *p = xmalloc(nprm * 4, "chain parameters");
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        const float *v[EC_NW] = {l->ln_in, l->ln_post_attn, l->ln_ffn, l->ln_post_ffn, c->moe[li] ? l->snorm : NULL,
                                 l->ga_branch, l->ga_resid, l->gf_branch, l->gf_resid};
        for (int k = 0; k < EC_NW; k++) {
            float *dst = p + ecc_w(li, k);
            if (v[k]) memcpy(dst, v[k], (size_t)H * 4); else for (int i = 0; i < H; i++) dst[i] = 1.f;
        }
    }
    E->o_final = (size_t)L * EC_NW * H;
    memcpy(p + E->o_final, m->norm, (size_t)H * 4);
    const int up_ok = cc_begin() && cc_write(E->prm, 0, p, nprm * 4) && cc_submit(1);
    free(p);
    if (!up_ok) { fprintf(stderr, "[ergo] CUDA chain off: its parameters did not reach the card; the per-matrix path\n"); return 0; }
    E->qkv_h = xmalloc((size_t)R * QKV * 4, "chain qkv"); E->ctx_h = xmalloc((size_t)R * qd * 4, "chain attention");
    E->r_h = xmalloc(RH, "chain routed sum"); E->xn_h = xmalloc(RH, "chain rows");
    E->lg_h = xmalloc((size_t)R * NE * 4, "chain logits"); E->pf_h = xmalloc((size_t)NE * 4, "chain read-ahead");
    E->sel = xmalloc((size_t)R * c->topk * sizeof(int), "chain routes"); E->wt = xmalloc((size_t)R * c->topk * 4, "chain weights");
    E->ok = 1;
    if (cc_ergo_attn_ready() && env_int("ERGO_CUDA_ATTN", 1)) {
        const int hd = c->head_dim, KVH = c->kv_heads, kd = KVH * hd;
        E->kv_cap = env_int("ERGO_CUDA_KV_CAP", 8192);
        E->ring = c->window + R - 1;   /* cc_attn_wr: the window and a step's rows */
        E->chk = env_int("ERGO_CUDA_ATTN_CHECK", 0);
        E->kc = calloc((size_t)L, sizeof *E->kc); E->vc = calloc((size_t)L, sizeof *E->vc);
        int ok = E->kc && E->vc && E->kv_cap >= R;
        size_t bytes = 0;
        for (int li = 0; li < L && ok; li++) {
            const size_t b = (size_t)KVH * (c->global[li] ? E->kv_cap : E->ring) * hd * 4;
            ok = (E->kc[li] = cc_buf(b, CC_DEV)) && (E->vc[li] = cc_buf(b, CC_DEV));
            bytes += 2 * b;
        }
        const size_t nwa = (size_t)L * 2 * hd + hd / 2;
        ok = ok && (E->wa = cc_buf(nwa * 4, CC_DEV)) && (E->sk = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_DEV)) &&
             (E->sv = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_DEV)) && (E->up_k = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_UP)) &&
             (E->up_v = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_UP)) && (E->dn_k = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_DOWN)) &&
             (E->dn_v = cc_buf((size_t)ECC_KV_CH * kd * 4, CC_DOWN)) && (E->dn_ctx = cc_buf((size_t)R * qd * 4, CC_DOWN));
        if (ok) {
            float *w = xmalloc(nwa * 4, "chain attention weights");
            for (int li = 0; li < L; li++) {
                memcpy(w + (size_t)li * 2 * hd, m->L[li].qn, (size_t)hd * 4);
                memcpy(w + (size_t)li * 2 * hd + hd, m->L[li].kn, (size_t)hd * 4);
            }
            for (int i = 0; i < hd / 2; i++) w[(size_t)L * 2 * hd + i] = 1.0f / powf(c->theta, (float)(2 * i) / (float)hd);   /* rope_init's */
            ok = cc_begin() && cc_write(E->wa, 0, w, nwa * 4) && cc_submit(1);
            free(w);
        }
        if (ok) {
            E->att = 1;
            fprintf(stderr, "[ergo] CUDA chain: attention on the card, the global layers' K/V for %d positions and the sliding "
                            "layers' rings of %d (%.2f GB); past %d the host's (ERGO_CUDA_ATTN=0: the host's always)\n",
                    E->kv_cap, E->ring, bytes / 1e9, E->kv_cap);
        } else {
            for (int li = 0; li < L; li++) { if (E->kc && E->kc[li]) cc_free(E->kc[li]); if (E->vc && E->vc[li]) cc_free(E->vc[li]); }
            free(E->kc); free(E->vc); E->kc = E->vc = NULL;
            CcBuf *more[] = {E->wa, E->sk, E->sv, E->up_k, E->up_v, E->dn_k, E->dn_v, E->dn_ctx};
            for (size_t i = 0; i < sizeof more / sizeof *more; i++) if (more[i]) cc_free(more[i]);
            E->wa = E->sk = E->sv = E->up_k = E->up_v = E->dn_k = E->dn_v = E->dn_ctx = NULL;
            fprintf(stderr, "[ergo] CUDA chain: the K/V caches did not fit on the card; attention stays on the host\n");
        }
    }
    fprintf(stderr, "[ergo] CUDA chain: steps of up to %d rows a layer at a time on the card, the host for the attention and "
                    "the routed experts (ERGO_CUDA_CHAIN=0: the per-matrix path)\n", R);
    return 1;
}

/* rows [0, n) of D floats each through RMSNorm with the weights at w_off */
static int ecc_norm(CcBuf *x, size_t x_off, size_t w_off, CcBuf *y, size_t y_off, int n, int D, float eps) {
    CcNorm p = {n, D, 1, (int)x_off, D, 0, (int)y_off, D, 0, (int)w_off, 0, 0, eps, 1.f};
    return cc_norm(x, g_ecc.prm, y, &p);
}
/* h = gate_b * norm(branch) + gate_r * h, the sandwich's second norm (ergo.c gate_in) */
static int ecc_gate_in(CcBuf *branch, int li, int ln, int gb, int gr, int n, int H, float eps) {
    ErgoCc *E = &g_ecc;
    if (!ecc_norm(branch, 0, ecc_w(li, ln), E->b, 0, n, H, eps)) return 0;
    CcEw g = {CC_EW_RESGATE, n * H, H, 0, 0, 0, 0, 0, 0, (int)ecc_w(li, gr), (int)ecc_w(li, gb), 1.f};
    return cc_ew(E->h, E->b, E->h, E->prm, E->prm, &g);
}
static int ecc_relu2(CcBuf *x, int n) {
    CcEw p = {CC_EW_RELU2, n, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
    return cc_ew(x, x, NULL, NULL, NULL, &p);
}
/* layer li's FFN into the stream: t holds the dense MLP's output, or rs (the routed sum) and sh */
static int ecc_join(Model *m, int li, int n) {
    ErgoCc *E = &g_ecc;
    const int H = m->c.hidden;
    if (m->c.moe[li]) {
        CcEw add = {CC_EW_ADD, n * H, H, 0, 0, 0, 0, 0, 0, 0, 0, 1.f};
        if (!cc_copy(E->rs, 0, E->up_r, 0, (size_t)n * H) || !ecc_norm(E->sh, 0, ecc_w(li, EC_SN), E->sh, 0, n, H, m->c.eps) ||
            !cc_ew(E->t, E->rs, E->sh, NULL, NULL, &add)) return 0;
    }
    return ecc_gate_in(E->t, li, EC_PF, EC_GFB, EC_GFR, n, H, m->c.eps);
}
static int ecc_submit(int wait) {
    const double t0 = wait ? now_s() : 0;
    const int ok = cc_submit(wait);
    if (wait) g_ecc.wait_ms += (now_s() - t0) * 1e3;
    g_ecc.frames++;
    return ok;
}
static void ecc_fail(const char *where) {
    fprintf(stderr, "[ergo] CUDA chain: %s failed on the card (lost %d); a sliding layer's ring already holds the step's rows, "
                    "so it cannot run again -- stopping\n", where, cc_lost());
    exit(1);
}

/* The host's rows the card lacks, [g_kv_dev, m->pos), up into the card's caches (a sliding layer's: its window's);
 * 0 when the host lacks them too */
static int ecc_kv_up(Model *m) {
    ErgoCc *E = &g_ecc;
    Cfg *c = &m->c;
    const int P = m->pos, kd = c->kv_heads * c->head_dim;
    if (g_kv_dev >= P) return 1;
    if (g_kv_host < P) return 0;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        const int glob = c->global[li];
        int from = g_kv_dev;
        if (!glob && from < P - (c->window - 1)) from = P - (c->window - 1);
        if (from < 0) from = 0;
        for (int p0 = from; p0 < P; p0 += ECC_KV_CH) {
            const int s = P - p0 < ECC_KV_CH ? P - p0 : ECC_KV_CH;
            float *hk = (float *)cc_ptr(E->up_k), *hv = (float *)cc_ptr(E->up_v);
            for (int t = 0; t < s; t++) {
                const int p = p0 + t, slot = glob ? p : p % l->rows;
                if (!glob && l->ring_pos[slot] != p) return 0;
                memcpy(hk + (size_t)t * kd, l->K + (size_t)slot * kd, (size_t)kd * 4);
                memcpy(hv + (size_t)t * kd, l->V + (size_t)slot * kd, (size_t)kd * 4);
            }
            CcErgoKv q = {s, c->kv_heads, c->head_dim, p0, glob ? E->kv_cap : E->ring, glob ? 0 : E->ring, 0};
            if (!cc_begin() || !cc_copy(E->sk, 0, E->up_k, 0, (size_t)s * kd) || !cc_copy(E->sv, 0, E->up_v, 0, (size_t)s * kd) ||
                !cc_ergo_kv(E->sk, E->sv, E->kc[li], E->vc[li], &q) || !cc_submit(1)) return 0;
        }
    }
    g_kv_dev = P;
    return 1;
}
/* The card's rows the host lacks, [g_kv_host, min(g_kv_dev, m->pos)), down into the host's cache (a sliding
 * layer's: its window's, into the ring with their positions) */
static void ecc_host_kv(Model *m) {
    ErgoCc *E = &g_ecc;
    if (!E->ok || !E->att) return;
    Cfg *c = &m->c;
    const int P = g_kv_dev < m->pos ? g_kv_dev : m->pos, kd = c->kv_heads * c->head_dim;
    if (g_kv_host >= P) return;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *l = &m->L[li];
        const int glob = c->global[li];
        int from = g_kv_host;
        if (!glob && from < P - (c->window - 1)) from = P - (c->window - 1);
        if (from < 0) from = 0;
        for (int p0 = from; p0 < P; p0 += ECC_KV_CH) {
            const int s = P - p0 < ECC_KV_CH ? P - p0 : ECC_KV_CH;
            CcErgoKv q = {s, c->kv_heads, c->head_dim, p0, glob ? E->kv_cap : E->ring, glob ? 0 : E->ring, 1};
            if (!cc_begin() || !cc_ergo_kv(E->sk, E->sv, E->kc[li], E->vc[li], &q) || !cc_copy(E->dn_k, 0, E->sk, 0, (size_t)s * kd) ||
                !cc_copy(E->dn_v, 0, E->sv, 0, (size_t)s * kd) || !cc_submit(1)) ecc_fail("reading the K/V cache back");
            const float *hk = (const float *)cc_ptr(E->dn_k), *hv = (const float *)cc_ptr(E->dn_v);
            for (int t = 0; t < s; t++) {
                const int p = p0 + t, slot = glob ? p : p % l->rows;
                memcpy(l->K + (size_t)slot * kd, hk + (size_t)t * kd, (size_t)kd * 4);
                memcpy(l->V + (size_t)slot * kd, hv + (size_t)t * kd, (size_t)kd * 4);
                if (!glob) l->ring_pos[slot] = p;
            }
        }
    }
    g_kv_host = P;
}
/* layer li's attention on the card into ctx: the prologue (ergo_qkn), then cc_attn over a global layer's cache or
 * cc_attn_wr over a sliding one's ring */
static int ecc_attn(Model *m, int li, int n) {
    ErgoCc *E = &g_ecc;
    Cfg *c = &m->c;
    const int glob = c->global[li], hd = c->head_dim, cap = glob ? E->kv_cap : E->ring;
    CcErgoQkn q = {n, c->heads, c->kv_heads, hd, E->qkv, m->pos, cap, glob ? 0 : E->ring, !glob,
                   li * 2 * hd, li * 2 * hd + hd, c->n_layers * 2 * hd, c->eps, glob ? c->qk_scale : 0.f};
    if (!cc_ergo_qkn(E->qk, E->wa, E->kc[li], E->vc[li], &q)) return 0;
    CcAttn a;
    memset(&a, 0, sizeof a);
    a.S = n; a.H = c->heads; a.KVH = c->kv_heads; a.hd = hd; a.pos_base = m->pos; a.cap = cap;
    a.q_off = 0; a.q_row = E->qkv; a.q_seg = hd; a.o_off = 0; a.o_row = E->qd; a.scale = 1.0f / sqrtf((float)hd);
    if (glob) return cc_attn(E->qk, E->kc[li], E->vc[li], E->ctx, NULL, NULL, &a);
    CcAttnW aw = {a, c->window, 0, 0};
    return cc_attn_wr(E->qk, E->kc[li], E->vc[li], E->ctx, NULL, NULL, &aw, E->ring);
}

/* One step of n rows at m->pos through the chain (forward's contract: logits NULL, [n, V] with all_rows,
 * else [V] for the last row); 0 when it does not take it. */
static int ecc_forward(Model *m, const int *ids, int n, float *logits, int all_rows) {
    ErgoCc *E = &g_ecc;
    if (!E->ok || n < 1 || n > E->rows) return 0;
    Cfg *c = &m->c;
    const int H = c->hidden, L = c->n_layers, NE = c->n_experts, QKV = E->qkv, qd = E->qd;
    const size_t nH = (size_t)n * H;
    /* attention on the card when the step's positions fit its caches and it holds the rows before them */
    const int att = E->att && m->pos + n <= E->kv_cap && ecc_kv_up(m);
    if (!att || E->chk) ecc_host_kv(m);   /* the host's attention (or the check's) reads its own cache */
    embed_rows(m, ids, n, E->r_h);
    memcpy(cc_ptr(E->up_x), E->r_h, nH * 4);
    for (int li = 0; li < L; li++) {
        Layer *l = &m->L[li];
        PROF0;
        /* A(li): the FFN before joins, the input norm, q/k/v */
        if (!cc_begin()) ecc_fail("a frame");
        int ok = li == 0 ? cc_copy(E->h, 0, E->up_x, 0, nH) : ecc_join(m, li - 1, n);
        ok = ok && ecc_norm(E->h, 0, ecc_w(li, EC_IN), E->xn, 0, n, H, c->eps) &&
             cc_matmul((ColiCudaTensor *)l->qkv.gt, E->xn, 0, E->qk, 0, n);
        if (att) {   /* the attention on the card, in the same frame as o */
            if (E->chk) ok = ok && cc_copy(E->dn_qkv, 0, E->qk, 0, (size_t)n * QKV);
            ok = ok && ecc_attn(m, li, n);
            if (!ok) ecc_fail("the attention");
            if (E->chk) {   /* ERGO_CUDA_ATTN_CHECK: the host's attention on the same q/k/v, against the card's */
                if (!cc_copy(E->dn_ctx, 0, E->ctx, 0, (size_t)n * qd) || !ecc_submit(1)) ecc_fail("the attention");
                memcpy(E->qkv_h, cc_ptr(E->dn_qkv), (size_t)n * QKV * 4);
                attention_core(m, li, E->qkv_h, n, m->pos, E->ctx_h);
                const float *dv = (const float *)cc_ptr(E->dn_ctx);
                double dmax = 0, vmax = 0;
                for (size_t i = 0; i < (size_t)n * qd; i++) {
                    const double dd = fabs((double)dv[i] - E->ctx_h[i]);
                    if (dd > dmax) dmax = dd;
                    if (fabs(E->ctx_h[i]) > vmax) vmax = fabs(E->ctx_h[i]);
                }
                const double rel = vmax > 0 ? dmax / vmax : 0;
                if (rel > E->chk_max) E->chk_max = rel;
                if (++E->chk_n % 2048 == 0 || rel > 1e-3)
                    fprintf(stderr, "[ergo] attention check: %llu layer steps, the largest difference %.3g of the largest output "
                                    "(this one: layer %d, %d rows at %d, %.3g)\n", E->chk_n, E->chk_max, li, n, m->pos, rel);
                if (!cc_begin()) ecc_fail("a frame");
            }
            PROF(PF_QKV);
        } else {
            ok = ok && cc_copy(E->dn_qkv, 0, E->qk, 0, (size_t)n * QKV);
            if (!ok || !ecc_submit(1)) ecc_fail("q/k/v");
            PROF(PF_QKV);
            memcpy(E->qkv_h, cc_ptr(E->dn_qkv), (size_t)n * QKV * 4);
            const double ta = now_s();
            attention_core(m, li, E->qkv_h, n, m->pos, E->ctx_h);
            m->t_attn += now_s() - ta;
            _pt0 = g_prof_on ? now_s() : 0;
            memcpy(cc_ptr(E->up_ctx), E->ctx_h, (size_t)n * qd * 4);
            if (!cc_begin()) ecc_fail("a frame");
            ok = cc_copy(E->ctx, 0, E->up_ctx, 0, (size_t)n * qd);
        }
        /* B(li): o, the attention's gate, the FFN norm, then the dense MLP or the router */
        ok = ok && cc_matmul((ColiCudaTensor *)l->o.gt, E->ctx, 0, E->t, 0, n) &&
             ecc_gate_in(E->t, li, EC_PA, EC_GAB, EC_GAR, n, H, c->eps) &&
             ecc_norm(E->h, 0, ecc_w(li, EC_FFN), E->xn, 0, n, H, c->eps);
        if (!c->moe[li]) {
            ok = ok && cc_matmul((ColiCudaTensor *)l->up.gt, E->xn, 0, E->su, 0, n) && ecc_relu2(E->su, n * l->up.O) &&
                 cc_matmul((ColiCudaTensor *)l->down.gt, E->su, 0, E->t, 0, n);
            if (!ok || !ecc_submit(0)) ecc_fail("the dense MLP");
            PROF(PF_SHARED);
            continue;
        }
        int nl = li + 1;
        while (nl < L && !c->moe[nl]) nl++;
        const int pf = n == 1 && nl < L && g_pf_k != 0 && m->L[nl].rdw.gt;   /* g_pf_k -1: not decided yet */
        ok = ok && cc_matmul((ColiCudaTensor *)l->rdw.gt, E->xn, 0, E->lg, 0, n) &&
             cc_copy(E->dn_lg, 0, E->lg, 0, (size_t)n * NE) && cc_copy(E->dn_xn, 0, E->xn, 0, nH);
        if (pf) ok = ok && ecc_norm(E->h, 0, ecc_w(nl, EC_FFN), E->b, 0, 1, H, c->eps) &&
                     cc_matmul((ColiCudaTensor *)m->L[nl].rdw.gt, E->b, 0, E->pf, 0, 1) && cc_copy(E->dn_pf, 0, E->pf, 0, (size_t)NE);
        if (!ok || !ecc_submit(1)) ecc_fail("o and the router");
        PROF(PF_O);
        /* S(li): the shared expert, not waited for */
        if (!cc_begin() || !cc_matmul((ColiCudaTensor *)l->sup.gt, E->xn, 0, E->su, 0, n) || !ecc_relu2(E->su, n * l->sup.O) ||
            !cc_matmul((ColiCudaTensor *)l->sdown.gt, E->su, 0, E->sh, 0, n) || !ecc_submit(0)) ecc_fail("the shared expert");
        PROF(PF_SHARED);
        /* the host: routes, the read-ahead's guess, the routed experts */
        memcpy(E->lg_h, cc_ptr(E->dn_lg), (size_t)n * NE * 4);
        route_rows(m, li, E->lg_h, n, E->sel, E->wt);
        PROF(PF_ROUTE);
        memcpy(E->xn_h, cc_ptr(E->dn_xn), nH * 4);
        if (pf) { memcpy(E->pf_h, cc_ptr(E->dn_pf), (size_t)NE * 4); g_pf_lg = E->pf_h; }
        routed_sum(m, li, E->xn_h, n, E->sel, E->wt, E->r_h);
        g_pf_lg = NULL;
        PROF(PF_EXPERTS);
        memcpy(cc_ptr(E->up_r), E->r_h, nH * 4);
    }
    /* the last FFN joins, the final norm, the head */
    PROF0;
    if (!cc_begin() || !ecc_join(m, L - 1, n)) ecc_fail("the last layer's FFN");
    const int from = logits && !all_rows ? n - 1 : 0, rows = n - from;
    if (logits) {
        const int V = c->vocab;
        if (!ecc_norm(E->h, (size_t)from * H, E->o_final, E->xn, 0, rows, H, c->eps) ||
            !cc_matmul((ColiCudaTensor *)m->head.gt, E->xn, 0, E->lo, 0, rows) || !cc_copy(E->dn_lo, 0, E->lo, 0, (size_t)rows * V))
            ecc_fail("the head");
    }
    if (!ecc_submit(1)) ecc_fail("the head");
    if (logits) memcpy(logits, cc_ptr(E->dn_lo), (size_t)rows * c->vocab * 4);
    PROF(PF_HEAD);
    if (att) {
        g_kv_dev = m->pos + n;
        if (E->chk && g_kv_host >= m->pos) g_kv_host = m->pos + n;   /* the check wrote the host's cache too */
    } else {
        g_kv_host = m->pos + n;
        if (g_kv_dev > m->pos) g_kv_dev = m->pos;
    }
    E->steps++;
    return 1;
}
#endif
