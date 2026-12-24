/*
 * test_wubu_nesting_isometry.c — Ground-up C11 verification of WuBu Nesting:
 *   1. Multi-shell NestingChain transition R(T(x)) across golden-ratio
 *      curvatures c_i = phi^(i-2) and scales s_i = phi^(-(i-2)/2) through
 *      dimensions d = 4 -> 8 -> 16 -> 32:
 *        - strict ball closure: c_i * ||x||^2 < 1
 *        - exact conformal factor preservation: lambda_{c_j}(R(T(x))) == lambda_{c_i}(x)
 *        - exact scale-normalized hyperbolic distance preservation:
 *            (1/s_j) * d_{c_j}(R(T(x)), R(T(y))) == (1/s_i) * d_{c_i}(x, y)
 *        - exact same-curvature isometric embedding (c_1 == c_2, d_1 <= d_2)
 *   2. n-D Mobius addition ball closure, identity, inverse, and exact left
 *      gyroassociativity (u (+) v) (+) w == u (+) (v (+) gyr[u,v] w) with
 *      explicit closed-form Thomas gyration and norm preservation.
 *
 * Zero third-party dependencies. Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror test_wubu_nesting_isometry.c -lm -o test_wubu_nesting_isometry
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DIM 32

/* Deterministic xorshift64* PRNG for reproducible tests */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static double rand_uniform(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

static double rand_sym(void) {
    return 2.0 * rand_uniform() - 1.0;
}

static double vec_dot(const double *a, const double *b, int d) {
    double s = 0.0;
    for (int i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

static double vec_norm_sq(const double *a, int d) {
    return vec_dot(a, a, d);
}

static double vec_dist_sq(const double *a, const double *b, int d) {
    double s = 0.0;
    for (int i = 0; i < d; i++) {
        double diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

static double vec_max_abs_diff(const double *a, const double *b, int d) {
    double m = 0.0;
    for (int i = 0; i < d; i++) {
        double e = fabs(a[i] - b[i]);
        if (e > m) m = e;
    }
    return m;
}

/* Sample a point strictly inside the curvature-c Poincare ball: c * ||x||^2 < r_frac^2 */
static void sample_in_ball(double *x, int d, double c, double r_frac) {
    double norm_sq = 0.0;
    for (int i = 0; i < d; i++) {
        x[i] = rand_sym();
        norm_sq += x[i] * x[i];
    }
    double norm = sqrt(norm_sq);
    if (norm < 1e-12) {
        x[0] = 1.0;
        norm = 1.0;
    }
    double target_r = (r_frac * (0.15 + 0.85 * rand_uniform())) / sqrt(c);
    double scale = target_r / norm;
    for (int i = 0; i < d; i++) x[i] *= scale;
}

/* Conformal factor lambda_c(x) = 2 / (1 - c * ||x||^2) */
static double conformal_factor(const double *x, int d, double c) {
    return 2.0 / (1.0 - c * vec_norm_sq(x, d));
}

/* Poincare hyperbolic distance d_c(x, y) = (1 / sqrt(c)) * acosh(1 + delta_c(x, y)) */
static double poincare_dist(const double *x, const double *y, int d, double c) {
    double nx2 = vec_norm_sq(x, d);
    double ny2 = vec_norm_sq(y, d);
    double dxy2 = vec_dist_sq(x, y, d);
    double delta = (2.0 * c * dxy2) / ((1.0 - c * nx2) * (1.0 - c * ny2));
    return (1.0 / sqrt(c)) * acosh(1.0 + delta);
}

/* Apply a deterministic orthogonal rotation R in SO(d) (product of Givens rotations) */
static void apply_orthogonal_rotation(const double *in, double *out, int d, int seed_offset) {
    for (int i = 0; i < d; i++) out[i] = in[i];
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < d - 1; i++) {
            int j = (i + pass + 1) % d;
            if (i == j) continue;
            double theta = 0.37 * (double)(i + 1) + 0.61 * (double)(pass + 1) + 0.19 * (double)seed_offset;
            double cs = cos(theta);
            double sn = sin(theta);
            double a = out[i];
            double b = out[j];
            out[i] = cs * a - sn * b;
            out[j] = sn * a + cs * b;
        }
    }
}

/* Inter-level WuBu Nesting transition: zero-pad d1 -> d2, scale by sqrt(c1 / c2), rotate by R */
static void nest_transition(const double *x, int d1, double c1,
                            double *out, int d2, double c2, int rot_seed) {
    double tmp[MAX_DIM];
    double s = sqrt(c1 / c2);
    for (int i = 0; i < d1; i++) tmp[i] = s * x[i];
    for (int i = d1; i < d2; i++) tmp[i] = 0.0;
    apply_orthogonal_rotation(tmp, out, d2, rot_seed);
}

/* n-D Mobius addition u (+) v in the curvature-c Poincare ball */
static void mobius_add_nd(const double *u, const double *v, double *out, int d, double c) {
    double ip = vec_dot(u, v, d);
    double nu = vec_norm_sq(u, d);
    double nv = vec_norm_sq(v, d);
    double A = 1.0 + 2.0 * c * ip + c * nv;
    double B = 1.0 - c * nu;
    double D = 1.0 + 2.0 * c * ip + c * c * nu * nv;
    double inv_D = 1.0 / D;
    for (int i = 0; i < d; i++) {
        out[i] = (A * u[i] + B * v[i]) * inv_D;
    }
}

/* Closed-form Thomas gyration gyr[u, v](w) in curvature-c Poincare ball:
 *   gyr[u, v](w) = w + 2 * (A_g * u + B_g * v) / D_g
 * where:
 *   A_g = -c^2 * <u, w> * ||v||^2 + c * <v, w> + 2 * c^2 * <u, v> * <v, w>
 *   B_g = -c^2 * <v, w> * ||u||^2 - c * <u, w>
 *   D_g = 1 + 2 * c * <u, v> + c^2 * ||u||^2 * ||v||^2
 */
static void thomas_gyration(const double *u, const double *v, const double *w,
                            double *out, int d, double c) {
    double uv = vec_dot(u, v, d);
    double uw = vec_dot(u, w, d);
    double vw = vec_dot(v, w, d);
    double nu = vec_norm_sq(u, d);
    double nv = vec_norm_sq(v, d);
    double A_g = -c * c * uw * nv + c * vw + 2.0 * c * c * uv * vw;
    double B_g = -c * c * vw * nu - c * uw;
    double D_g = 1.0 + 2.0 * c * uv + c * c * nu * nv;
    double coeff = 2.0 / D_g;
    for (int i = 0; i < d; i++) {
        out[i] = w[i] + coeff * (A_g * u[i] + B_g * v[i]);
    }
}

int main(void) {
    const double phi = (1.0 + sqrt(5.0)) * 0.5;
    const int dims[4] = {4, 8, 16, 32};
    double curv[4];
    double scale[4];
    for (int i = 0; i < 4; i++) {
        curv[i] = pow(phi, (double)i - 2.0);
        scale[i] = pow(phi, -(((double)i - 2.0) * 0.5));
    }

    int failures = 0;
    const double tol = 1e-6;

    printf("=== WuBu Nesting C11 Isometry & n-D Mobius Gyrogroup Verification ===\n");

    /* 1. Multi-shell golden NestingChain transitions: d = 4 -> 8 -> 16 -> 32 */
    double max_cf_err = 0.0;
    double max_dist_err = 0.0;
    double max_same_c_err = 0.0;
    int ball_violations = 0;
    const int n_trials = 200;

    for (int t = 0; t < n_trials; t++) {
        double x[MAX_DIM], y[MAX_DIM];
        sample_in_ball(x, dims[0], curv[0], 0.92);
        sample_in_ball(y, dims[0], curv[0], 0.92);

        double cf0 = conformal_factor(x, dims[0], curv[0]);
        double sdist0 = (1.0 / scale[0]) * poincare_dist(x, y, dims[0], curv[0]);

        double cur_x[MAX_DIM], cur_y[MAX_DIM];
        memcpy(cur_x, x, (size_t)dims[0] * sizeof(double));
        memcpy(cur_y, y, (size_t)dims[0] * sizeof(double));

        for (int lvl = 0; lvl < 3; lvl++) {
            double nxt_x[MAX_DIM], nxt_y[MAX_DIM];
            nest_transition(cur_x, dims[lvl], curv[lvl],
                            nxt_x, dims[lvl + 1], curv[lvl + 1], t * 10 + lvl);
            nest_transition(cur_y, dims[lvl], curv[lvl],
                            nxt_y, dims[lvl + 1], curv[lvl + 1], t * 10 + lvl);

            if (curv[lvl + 1] * vec_norm_sq(nxt_x, dims[lvl + 1]) >= 1.0 ||
                curv[lvl + 1] * vec_norm_sq(nxt_y, dims[lvl + 1]) >= 1.0) {
                ball_violations++;
            }

            double cf = conformal_factor(nxt_x, dims[lvl + 1], curv[lvl + 1]);
            double cf_err = fabs(cf - cf0);
            if (cf_err > max_cf_err) max_cf_err = cf_err;

            double sdist = (1.0 / scale[lvl + 1]) *
                           poincare_dist(nxt_x, nxt_y, dims[lvl + 1], curv[lvl + 1]);
            double dist_err = fabs(sdist - sdist0);
            if (dist_err > max_dist_err) max_dist_err = dist_err;

            /* Also verify exact same-curvature isometric embedding d_c(R(T x), R(T y)) == d_c(x, y) */
            double same_x[MAX_DIM], same_y[MAX_DIM];
            nest_transition(cur_x, dims[lvl], curv[lvl],
                            same_x, dims[lvl + 1], curv[lvl], t * 10 + lvl + 77);
            nest_transition(cur_y, dims[lvl], curv[lvl],
                            same_y, dims[lvl + 1], curv[lvl], t * 10 + lvl + 77);
            double d_before = poincare_dist(cur_x, cur_y, dims[lvl], curv[lvl]);
            double d_after = poincare_dist(same_x, same_y, dims[lvl + 1], curv[lvl]);
            double sc_err = fabs(d_after - d_before);
            if (sc_err > max_same_c_err) max_same_c_err = sc_err;

            memcpy(cur_x, nxt_x, (size_t)dims[lvl + 1] * sizeof(double));
            memcpy(cur_y, nxt_y, (size_t)dims[lvl + 1] * sizeof(double));
        }
    }

    printf("Test 1 (Ball closure across 4->8->16->32):      %s (violations=%d)\n",
           ball_violations == 0 ? "PASS" : "FAIL", ball_violations);
    printf("Test 2 (Conformal factor invariance):           %s (max_err=%.3e)\n",
           max_cf_err < tol ? "PASS" : "FAIL", max_cf_err);
    printf("Test 3 (Scaled hyperbolic isometry (1/s)*d_c):  %s (max_err=%.3e)\n",
           max_dist_err < tol ? "PASS" : "FAIL", max_dist_err);
    printf("Test 4 (Same-curvature isometric embedding):    %s (max_err=%.3e)\n",
           max_same_c_err < tol ? "PASS" : "FAIL", max_same_c_err);

    if (ball_violations != 0) failures++;
    if (max_cf_err >= tol) failures++;
    if (max_dist_err >= tol) failures++;
    if (max_same_c_err >= tol) failures++;

    /* 2. n-D Mobius addition ball closure, identities, inverse, and left gyroassociativity */
    int mobius_ball_violations = 0;
    double max_id_err = 0.0;
    double max_inv_err = 0.0;
    double max_gyroassoc_err = 0.0;
    double max_gyr_norm_err = 0.0;

    for (int lvl = 0; lvl < 4; lvl++) {
        int d = dims[lvl];
        double c = curv[lvl];
        double zero[MAX_DIM];
        memset(zero, 0, sizeof(zero));

        for (int t = 0; t < 100; t++) {
            double u[MAX_DIM], v[MAX_DIM], w[MAX_DIM];
            double uv[MAX_DIM], lhs[MAX_DIM], vw_g[MAX_DIM], rhs[MAX_DIM], gyr_w[MAX_DIM];
            double id_l[MAX_DIM], id_r[MAX_DIM], neg_u[MAX_DIM], inv_res[MAX_DIM];

            sample_in_ball(u, d, c, 0.85);
            sample_in_ball(v, d, c, 0.85);
            sample_in_ball(w, d, c, 0.85);

            mobius_add_nd(u, v, uv, d, c);
            if (c * vec_norm_sq(uv, d) >= 1.0) mobius_ball_violations++;

            /* Left & right identity */
            mobius_add_nd(zero, v, id_l, d, c);
            mobius_add_nd(u, zero, id_r, d, c);
            double e_idl = vec_max_abs_diff(id_l, v, d);
            double e_idr = vec_max_abs_diff(id_r, u, d);
            if (e_idl > max_id_err) max_id_err = e_idl;
            if (e_idr > max_id_err) max_id_err = e_idr;

            /* Inverse: u (+) (-u) == 0 */
            for (int i = 0; i < d; i++) neg_u[i] = -u[i];
            mobius_add_nd(u, neg_u, inv_res, d, c);
            double e_inv = vec_max_abs_diff(inv_res, zero, d);
            if (e_inv > max_inv_err) max_inv_err = e_inv;

            /* Left gyroassociativity:  u (+) (v (+) w) == (u (+) v) (+) gyr[u, v](w)
             * Right gyroassociativity: (u (+) v) (+) w == u (+) (v (+) gyr[v, u](w)) */
            double vw[MAX_DIM], u_vw[MAX_DIM], uv_gyr[MAX_DIM];
            mobius_add_nd(v, w, vw, d, c);
            mobius_add_nd(u, vw, u_vw, d, c);
            thomas_gyration(u, v, w, gyr_w, d, c);
            double e_gn = fabs(sqrt(vec_norm_sq(gyr_w, d)) - sqrt(vec_norm_sq(w, d)));
            if (e_gn > max_gyr_norm_err) max_gyr_norm_err = e_gn;
            mobius_add_nd(uv, gyr_w, uv_gyr, d, c);
            double e_lga = vec_max_abs_diff(u_vw, uv_gyr, d);
            if (e_lga > max_gyroassoc_err) max_gyroassoc_err = e_lga;

            double gyr_vu_w[MAX_DIM];
            mobius_add_nd(uv, w, lhs, d, c);
            thomas_gyration(v, u, w, gyr_vu_w, d, c);
            mobius_add_nd(v, gyr_vu_w, vw_g, d, c);
            mobius_add_nd(u, vw_g, rhs, d, c);
            double e_rga = vec_max_abs_diff(lhs, rhs, d);
            if (e_rga > max_gyroassoc_err) max_gyroassoc_err = e_rga;
        }
    }

    printf("Test 5 (n-D Mobius addition ball closure):      %s (violations=%d)\n",
           mobius_ball_violations == 0 ? "PASS" : "FAIL", mobius_ball_violations);
    printf("Test 6 (n-D Mobius identity & inverse):         %s (id_err=%.3e, inv_err=%.3e)\n",
           (max_id_err < tol && max_inv_err < tol) ? "PASS" : "FAIL", max_id_err, max_inv_err);
    printf("Test 7 (n-D Left gyroassociativity & gyr norm): %s (ga_err=%.3e, norm_err=%.3e)\n",
           (max_gyroassoc_err < tol && max_gyr_norm_err < tol) ? "PASS" : "FAIL",
           max_gyroassoc_err, max_gyr_norm_err);

    if (mobius_ball_violations != 0) failures++;
    if (max_id_err >= tol || max_inv_err >= tol) failures++;
    if (max_gyroassoc_err >= tol || max_gyr_norm_err >= tol) failures++;

    printf("\n=== %s (%d/7 passed) ===\n",
           failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", 7 - failures);
    return failures == 0 ? 0 : 1;
}
