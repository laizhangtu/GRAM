/**
 * Post-refinement / progressive refinement / GNC.
 */

#include "gram/refinement.hpp"
#include "gram/svd_solver.hpp"

#include <algorithm>
#include <cmath>

namespace gram {

// Internal helpers
static void apply_transform(
    const MatrixX& src,
    Scalar s, const Matrix3& R, const Vector3& t,
    MatrixX& pred, VectorX& residuals, const MatrixX& dst)
{
    const Index n = src.rows();
    pred.resize(n, 3);
    residuals.resize(n);
    for (Index i = 0; i < n; ++i) {
        Vector3 p = s * R * src.row(i).transpose() + t;
        pred.row(i) = p.transpose();
        residuals(i) = (p - dst.row(i).transpose()).norm();
    }
}

static void decompose_T(const Matrix4& T, Matrix3& R, Vector3& t, Scalar& s, bool with_scaling) {
    Matrix3 sR = T.block<3, 3>(0, 0);
    t = T.block<3, 1>(0, 3);
    if (with_scaling) {
        s = sR.col(0).norm();
    } else {
        s = 1.0f;
    }
    R = sR / std::max(s, kEps);
}

static Stats make_final_stats(
    const MatrixX& src, const MatrixX& dst,
    Scalar s, const Matrix3& R, const Vector3& t,
    Scalar tau_inlier)
{
    MatrixX pred;
    VectorX res;
    apply_transform(src, s, R, t, pred, res, dst);

    const Index n = src.rows();
    int inliers = 0;
    Scalar rms_sum = 0;
    for (Index i = 0; i < n; ++i) {
        if (res(i) < tau_inlier) {
            ++inliers;
            rms_sum += res(i) * res(i);
        }
    }

    Stats st;
    st.set("num_inliers", inliers);
    st.set("num_total", static_cast<int>(n));
    st.set("inlier_ratio", inliers > 0 ? static_cast<double>(inliers) / n : 0.0);
    st.set("rms", inliers > 0 ? std::sqrt(static_cast<double>(rms_sum) / inliers) : 1e18);
    return st;
}

// -€-€ post_refinement -€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€
std::pair<Matrix4, Stats> post_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    int    num_iter,
    Scalar tau_inlier,
    bool   use_weights,
    bool   with_scaling,
    bool   classic_style)
{
    Matrix3 R; Vector3 t; Scalar s;
    decompose_T(initial_T, R, t, s, with_scaling);

    int prev_inlier_num = 0;
    Matrix4 T = initial_T;

    for (int it = 0; it < num_iter; ++it) {
        MatrixX pred;
        VectorX residuals;
        apply_transform(src, s, R, t, pred, residuals, dst);

        // inlier mask
        const Index n = src.rows();
        std::vector<Index> inlier_idx;
        for (Index i = 0; i < n; ++i)
            if (residuals(i) < tau_inlier)
                inlier_idx.push_back(i);

        int inlier_num = static_cast<int>(inlier_idx.size());
        if (std::abs(inlier_num - prev_inlier_num) < 1) break;
        prev_inlier_num = inlier_num;
        if (inlier_num < 3) break;

        if (classic_style) {
            MatrixX src_in(inlier_num, 3), dst_in(inlier_num, 3);
            VectorX w_in(inlier_num);
            for (int k = 0; k < inlier_num; ++k) {
                Index idx = inlier_idx[k];
                src_in.row(k) = src.row(idx);
                dst_in.row(k) = dst.row(idx);
                if (use_weights) {
                    Scalar r = residuals(idx);
                    w_in(k) = 1.0f / (1.0f + (r / tau_inlier) * (r / tau_inlier));
                } else {
                    w_in(k) = 1.0f;
                }
            }
            auto res = rigid_transform_3d(src_in, dst_in, w_in, with_scaling);
            R = res.R; t = res.t; T = res.T; s = res.s;
        } else {
            VectorX w(n);
            for (Index i = 0; i < n; ++i) {
                bool is_in = (residuals(i) < tau_inlier);
                if (use_weights && is_in) {
                    Scalar r = residuals(i);
                    w(i) = 1.0f / (1.0f + (r / tau_inlier) * (r / tau_inlier));
                } else {
                    w(i) = is_in ? 1.0f : 0.0f;
                }
            }
            auto res = rigid_transform_3d(src, dst, w, with_scaling);
            R = res.R; t = res.t; T = res.T; s = res.s;
        }
        if (!with_scaling) s = 1.0f;
    }

    Stats st = make_final_stats(src, dst, s, R, t, tau_inlier);
    return {T, st};
}

// -€-€ progressive_refinement -€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€-€
std::pair<Matrix4, Stats> progressive_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    int            num_iter,
    Scalar         tau_start,
    Scalar         tau_end,
    WeightSchedule schedule,
    bool           with_scaling)
{
    Matrix3 R; Vector3 t; Scalar s;
    decompose_T(initial_T, R, t, s, with_scaling);

    int prev_inlier_num = 0;
    Matrix4 best_T = initial_T;
    int best_inliers = 0;
    Matrix4 T = initial_T;
    const Index n = src.rows();

    for (int it = 0; it < num_iter; ++it) {
        Scalar progress = static_cast<Scalar>(it) / std::max(num_iter - 1, 1);
        Scalar tau = tau_start * std::pow(tau_end / tau_start, progress);

        MatrixX pred;
        VectorX residuals;
        apply_transform(src, s, R, t, pred, residuals, dst);

        std::vector<Index> inlier_idx;
        for (Index i = 0; i < n; ++i)
            if (residuals(i) < tau)
                inlier_idx.push_back(i);

        int inlier_num = static_cast<int>(inlier_idx.size());
        if (it > 5 && std::abs(inlier_num - prev_inlier_num) < 1) break;
        prev_inlier_num = inlier_num;
        if (inlier_num < 3) continue;

        // weights
        VectorX w(n);
        for (Index i = 0; i < n; ++i) {
            Scalar r = residuals(i);
            if (schedule == WeightSchedule::Constant) {
                w(i) = 1.0f / (1.0f + (r / tau) * (r / tau));
            } else if (schedule == WeightSchedule::Annealing) {
                Scalar hardness = 1.0f + 4.0f * progress;
                w(i) = 1.0f / (1.0f + std::pow(r / tau, 2.0f * hardness));
            } else { // GNC
                Scalar mu = 1.0f - 0.9f * progress;
                Scalar denom = r * r + mu * tau * tau + 1e-12f;
                w(i) = (mu * tau * tau) / (denom * denom);
            }
        }

        // extract inliers
        int ni = static_cast<int>(inlier_idx.size());
        MatrixX src_in(ni, 3), dst_in(ni, 3);
        VectorX w_in(ni);
        for (int k = 0; k < ni; ++k) {
            Index idx = inlier_idx[k];
            src_in.row(k) = src.row(idx);
            dst_in.row(k) = dst.row(idx);
            w_in(k) = w(idx);
        }

        auto res = rigid_transform_3d(src_in, dst_in, w_in, with_scaling);
        R = res.R; t = res.t; T = res.T; s = res.s;
        if (!with_scaling) s = 1.0f;

        if (inlier_num > best_inliers) {
            best_inliers = inlier_num;
            best_T = T;
        }
    }

    Matrix4 T_final = (best_inliers > 0) ? best_T : T;
    Matrix3 Rf; Vector3 tf; Scalar sf;
    decompose_T(T_final, Rf, tf, sf, with_scaling);
    Stats st = make_final_stats(src, dst, sf, Rf, tf, tau_end);
    st.set("refine_mode", std::string("progressive"));
    return {T_final, st};
}

// GNC refinement
std::pair<Matrix4, Stats> gnc_robust_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    int    num_iter,
    Scalar mu_start,
    Scalar mu_end,
    bool   with_scaling)
{
    Matrix3 R; Vector3 t; Scalar s;
    decompose_T(initial_T, R, t, s, with_scaling);

    Scalar c_sq = tau_inlier * tau_inlier;
    Matrix4 T = initial_T;

    for (int it = 0; it < num_iter; ++it) {
        Scalar progress = static_cast<Scalar>(it) / std::max(num_iter - 1, 1);
        Scalar mu = mu_start * std::pow(mu_end / mu_start, progress);

        MatrixX pred;
        VectorX residuals;
        apply_transform(src, s, R, t, pred, residuals, dst);

        const Index n = src.rows();
        VectorX w(n);
        for (Index i = 0; i < n; ++i) {
            Scalar r_sq = residuals(i) * residuals(i);
            w(i) = (mu * c_sq) / (r_sq + mu * c_sq + 1e-12f);
        }

        auto res = rigid_transform_3d(src, dst, w, with_scaling);
        R = res.R; t = res.t; T = res.T; s = res.s;
        if (!with_scaling) s = 1.0f;
    }

    Stats st = make_final_stats(src, dst, s, R, t, tau_inlier);
    st.set("refine_mode", std::string("gnc"));
    return {T, st};
}

}  // namespace gram

