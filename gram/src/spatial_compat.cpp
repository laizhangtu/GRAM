/**
 * Spatial compatibility implementation.
 */

#include "gram/spatial_compat.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace gram {

// Pairwise Euclidean distances
MatrixX pairwise_distance(const MatrixX& pts) {
    // pts: (N, 3)
    const Index n = pts.rows();
    // ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a*b
    VectorX sq = pts.rowwise().squaredNorm();                  // (N,)
    MatrixX D2 = sq.replicate(1, n) + sq.transpose().replicate(n, 1)
                 - 2.0f * pts * pts.transpose();
    // clamp numerical negatives then sqrt
    D2 = D2.cwiseMax(0.0f);
    return D2.cwiseSqrt();
}

// SC / SC2
MatrixX compute_spatial_compatibility(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau,
    bool   use_sc2,
    bool   hard,
    Scalar radiu_nms)
{
    const Index n = src.rows();

    MatrixX src_dist = pairwise_distance(src);
    MatrixX dst_dist = pairwise_distance(dst);
    MatrixX cross_dist = (src_dist - dst_dist).cwiseAbs();

    MatrixX SC(n, n);
    if (hard) {
        SC = (cross_dist.array() < tau).cast<Scalar>();
    } else {
        SC = (1.0f - (cross_dist.array() / tau).square()).cwiseMax(0.0f).cwiseMin(1.0f);
    }

    // NMS mask
    if (radiu_nms > 0) {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j)
                if (src_dist(i, j) + dst_dist(i, j) <= radiu_nms)
                    SC(i, j) = 0.0f;
    }

    // Remove self-loops.
    SC.diagonal().setZero();

    // SC2
    if (use_sc2) {
        MatrixX SC2 = (SC * SC).cwiseProduct(SC);
        return SC2;
    }
    return SC;
}

// Multi-scale pyramid
std::pair<MatrixX, VectorX> compute_multiscale_compatibility(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Scalar>& tau_list,
    Scalar     radiu_nms,
    FusionMode fusion)
{
    const Index n = src.rows();
    const int L = static_cast<int>(tau_list.size());

    MatrixX src_dist = pairwise_distance(src);
    MatrixX dst_dist = pairwise_distance(dst);
    MatrixX cross_dist = (src_dist - dst_dist).cwiseAbs();

    // NMS + diag mask (pre-compute boolean)
    MatrixX nms_mask = MatrixX::Zero(n, n);
    if (radiu_nms > 0) {
        nms_mask = ((src_dist + dst_dist).array() <= radiu_nms).cast<Scalar>();
    }
    for (Index i = 0; i < n; ++i) nms_mask(i, i) = 1.0f;

    std::vector<MatrixX> SC2_list;
    VectorX inlier_ratios(L);

    for (int l = 0; l < L; ++l) {
        Scalar tau = tau_list[l];
        MatrixX C = (cross_dist.array() < tau).cast<Scalar>();
        // apply mask
        C = C.cwiseProduct(MatrixX::Ones(n, n) - nms_mask);
        MatrixX SC2 = (C * C).cwiseProduct(C);
        SC2_list.push_back(SC2);
        inlier_ratios(l) = C.sum() / static_cast<Scalar>(n * n - n + kEps);
    }

    // quality (optimal density ~0.2)
    VectorX quality = (-(inlier_ratios.array() - 0.2f).square() / 0.08f).exp();
    VectorX scale_weights = quality / (quality.sum() + kEps);

    MatrixX SC2_fused = MatrixX::Zero(n, n);

    if (fusion == FusionMode::Sum) {
        for (auto& m : SC2_list) SC2_fused += m;
        SC2_fused /= static_cast<Scalar>(L);
    } else if (fusion == FusionMode::Max) {
        SC2_fused = SC2_list[0];
        for (int l = 1; l < L; ++l)
            SC2_fused = SC2_fused.cwiseMax(SC2_list[l]);
    } else {  // Adaptive
        for (int l = 0; l < L; ++l)
            SC2_fused += scale_weights(l) * SC2_list[l];
    }

    return {SC2_fused, scale_weights};
}

// Adaptive threshold
Scalar compute_adaptive_tau(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar target_density,
    Scalar min_tau,
    Scalar max_tau)
{
    const Index n = src.rows();

    MatrixX src_dist = pairwise_distance(src);
    MatrixX dst_dist = pairwise_distance(dst);
    MatrixX cross_dist = (src_dist - dst_dist).cwiseAbs();

    // flatten upper triangle (excl. diag)
    std::vector<Scalar> vals;
    vals.reserve(n * (n - 1) / 2);
    for (Index i = 0; i < n; ++i)
        for (Index j = i + 1; j < n; ++j)
            vals.push_back(cross_dist(i, j));

    if (vals.empty()) return min_tau;

    // quantile
    auto pos = static_cast<size_t>(target_density * static_cast<Scalar>(vals.size()));
    pos = std::min(pos, vals.size() - 1);
    std::nth_element(vals.begin(), vals.begin() + static_cast<long>(pos), vals.end());
    Scalar tau = vals[pos];
    return std::clamp(tau, min_tau, max_tau);
}

// Power iteration
VectorX power_iteration_weights(
    const MatrixX& M,
    int   num_iter,
    Scalar eps)
{
    const Index n = M.rows();
    // Use double precision for stable convergence.
    MatrixXd Md = M.cast<double>();
    VectorXd v = VectorXd::Ones(n);

    for (int it = 0; it < num_iter; ++it) {
        VectorXd v_new = Md * v;
        double norm = v_new.norm();
        if (norm < static_cast<double>(eps)) break;
        v_new /= (norm + static_cast<double>(eps));
        if ((v - v_new).norm() < static_cast<double>(eps)) { v = v_new; break; }
        v = v_new;
    }

    // clamp & normalize
    v = v.cwiseMax(0.0);
    double s = v.sum() + static_cast<double>(eps);
    v /= s;
    return v.cast<Scalar>();
}

// Scale-consistency variance
ScaleDiag estimate_scale_consistency_variance(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Eigen::Vector3i>& cliques,
    int max_cliques)
{
    ScaleDiag diag;
    if (cliques.empty()) return diag;

    int k = std::min(max_cliques, static_cast<int>(cliques.size()));
    if (k <= 0) return diag;

    constexpr double eps = 1e-6;
    std::vector<double> log_scales;

    for (int ci = 0; ci < k; ++ci) {
        auto& c = cliques[ci];
        // pairwise ratios within clique
        std::vector<double> ratios;
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                double ds = (src.row(c[a]) - src.row(c[b])).norm();
                double dd = (dst.row(c[a]) - dst.row(c[b])).norm();
                if (ds > eps) ratios.push_back(dd / ds);
            }
        }
        if (ratios.empty()) continue;
        // median ratio
        std::sort(ratios.begin(), ratios.end());
        double med = ratios[ratios.size() / 2];
        if (std::isfinite(med) && med > eps)
            log_scales.push_back(std::log(med));
    }

    if (log_scales.empty()) return diag;

    diag.num_scales = static_cast<int>(log_scales.size());
    double sum = std::accumulate(log_scales.begin(), log_scales.end(), 0.0);
    double mean = sum / static_cast<double>(log_scales.size());
    diag.mean_scale = std::exp(mean);

    if (log_scales.size() <= 1) {
        diag.scale_var = 0.0;
        diag.scale_std = 0.0;
    } else {
        double var = 0.0;
        for (auto v : log_scales) var += (v - mean) * (v - mean);
        var /= static_cast<double>(log_scales.size());
        diag.scale_var = var;
        diag.scale_std = std::sqrt(std::max(var, 0.0));
    }
    return diag;
}

// Automatic scale-mode selection
ScaleModeResult auto_select_scale_mode(
    const ScaleDiag& diag,
    Scalar var_threshold,
    Scalar mean_dev_threshold,
    int    min_scales)
{
    double mean_log_dev = std::abs(std::log(std::max(diag.mean_scale, 1e-8)));
    bool plausible = (diag.mean_scale >= 0.5 && diag.mean_scale <= 2.0);

    if (diag.num_scales >= min_scales
        && diag.scale_var <= static_cast<double>(var_threshold)
        && mean_log_dev >= static_cast<double>(mean_dev_threshold)
        && plausible) {
        return {true, RefineMode::Progressive, "sim3_annealing"};
    }
    return {false, RefineMode::Classic, "se3_refine"};
}

}  // namespace gram

