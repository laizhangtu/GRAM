/**
 * Unified registration entry implementation.
 */

#include "gram/registration.hpp"
#include "gram/spatial_compat.hpp"
#include "gram/svd_solver.hpp"
#include "gram/clique.hpp"
#include "gram/gpu_backend.hpp"
#include "gram/refinement.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace gram {

// Internal: advanced algorithm implementation
static TransformResult advanced_registration_impl(
    const MatrixX& src,
    const MatrixX& dst,
    const RegistrationConfig& cfg,
    Stats& stats)
{
    const Index n = src.rows();
    stats.set("method", std::string("advanced_gpu"));
    const bool use_gpu_backend = cfg.use_gpu && gpu_backend_available();
    stats.set("gpu_backend", use_gpu_backend ? 1 : 0);

    // Step 1: multi-scale compatibility.
    MatrixX SC2;
    if (cfg.use_multiscale) {
        std::vector<Scalar> tau_list = {
            cfg.tau_compat * 0.7f, cfg.tau_compat,
            cfg.tau_compat * 1.5f, cfg.tau_compat * 2.5f};
        auto [sc2_fused, sw] = use_gpu_backend
            ? compute_multiscale_compatibility_gpu(src, dst, tau_list, cfg.radiu_nms, FusionMode::Adaptive, cfg.gpu_device)
            : compute_multiscale_compatibility(src, dst, tau_list, cfg.radiu_nms, FusionMode::Adaptive);
        SC2 = sc2_fused;
        stats.set("multiscale", 1);
    } else {
        SC2 = use_gpu_backend
            ? compute_spatial_compatibility_gpu(src, dst, cfg.tau_compat, true, cfg.hard, cfg.radiu_nms, cfg.gpu_device)
            : compute_spatial_compatibility(src, dst, cfg.tau_compat, true, cfg.hard, cfg.radiu_nms);
        stats.set("multiscale", 0);
    }

    // SC2 weights
    VectorX SC2_row_sum = SC2.rowwise().sum();
    Scalar rs_sum = SC2_row_sum.sum() + kEps;
    VectorX SC2_weights = SC2_row_sum / rs_sum;

    // Power-iteration weights.
    VectorX weights_pi = power_iteration_weights(SC2);

    // Step 2: hierarchical hypotheses.
    std::vector<Clique> cliques_3;
    std::vector<std::vector<Clique>> larger;
    if (cfg.use_4clique) {
        cliques_3 = use_gpu_backend
            ? find_3cliques_fast_gpu(SC2, cfg.num_pivot, 2, cfg.gpu_device)
            : find_3cliques_fast(SC2, cfg.num_pivot, 2);
        if (!cliques_3.empty()) {
            auto c4 = extend_cliques_to_k(SC2, cliques_3, 4);
            if (!c4.empty()) larger.push_back(std::move(c4));
        }
    } else {
        cliques_3 = use_gpu_backend
            ? find_3cliques_fast_gpu(SC2, cfg.num_pivot, 2, cfg.gpu_device)
            : find_3cliques_fast(SC2, cfg.num_pivot, 2);
    }
    stats.set("n_cliques_3", static_cast<int>(cliques_3.size()));

    // Collect candidate transforms.
    std::vector<Matrix4> candidate_T;

    // 3-clique
    if (!cliques_3.empty()) {
        auto hr = use_gpu_backend
            ? evaluate_clique_hypotheses_batch_gpu(cliques_3, src, dst, cfg.tau_inlier, cfg.with_scaling, cfg.metric, cfg.gpu_device)
            : evaluate_clique_hypotheses_batch(cliques_3, src, dst, cfg.tau_inlier, cfg.with_scaling, cfg.metric);

        // select top-k via confidence scoring
        VectorX scores;
        VectorX inlier_counts_v;
        if (cfg.use_confidence_scoring) {
            auto [sc, ic] = use_gpu_backend
                ? confidence_weighted_scoring_gpu(hr.all_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha, cfg.gpu_device)
                : confidence_weighted_scoring(hr.all_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha);
            scores = sc; inlier_counts_v = ic;
        } else {
            auto [sc, ic] = use_gpu_backend
                ? score_transform_batch_gpu(hr.all_T, src, dst, cfg.tau_inlier, cfg.metric, cfg.gpu_device)
                : score_transform_batch(hr.all_T, src, dst, cfg.tau_inlier, cfg.metric);
            scores = sc; inlier_counts_v = ic;
        }

        int k = cfg.use_multi_hypo ? std::min(cfg.num_hypo, static_cast<int>(hr.all_T.size())) : 1;
        // top-k indices
        std::vector<int> indices(scores.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
            [&](int a, int b) { return scores(a) > scores(b); });
        for (int i = 0; i < k; ++i)
            candidate_T.push_back(hr.all_T[indices[i]]);
    }

    // 4-clique
    if (cfg.use_4clique && !larger.empty() && !larger[0].empty()) {
        auto hr4 = use_gpu_backend
            ? evaluate_clique_hypotheses_batch_gpu(larger[0], src, dst, cfg.tau_inlier, cfg.with_scaling, cfg.metric, cfg.gpu_device)
            : evaluate_clique_hypotheses_batch(larger[0], src, dst, cfg.tau_inlier, cfg.with_scaling, cfg.metric);

        VectorX scores;
        VectorX ic;
        if (cfg.use_confidence_scoring) {
            std::tie(scores, ic) = use_gpu_backend
                ? confidence_weighted_scoring_gpu(hr4.all_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha, cfg.gpu_device)
                : confidence_weighted_scoring(hr4.all_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha);
        } else {
            std::tie(scores, ic) = use_gpu_backend
                ? score_transform_batch_gpu(hr4.all_T, src, dst, cfg.tau_inlier, cfg.metric, cfg.gpu_device)
                : score_transform_batch(hr4.all_T, src, dst, cfg.tau_inlier, cfg.metric);
        }

        int k = cfg.use_multi_hypo ? std::min(std::max(1, cfg.num_hypo / 2),
                                               static_cast<int>(hr4.all_T.size())) : 1;
        std::vector<int> indices(scores.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
            [&](int a, int b) { return scores(a) > scores(b); });
        for (int i = 0; i < k; ++i)
            candidate_T.push_back(hr4.all_T[indices[i]]);
    }

    // LGR
    if (cfg.use_lgr && n >= 6) {
        Scalar kp = std::clamp(cfg.lgr_keep_ratio, 0.05f, 1.0f);
        int k_keep = std::max(6, static_cast<int>(std::round(n * kp)));
        k_keep = std::min(k_keep, static_cast<int>(n));
        // top-weight indices
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k_keep, idx.end(),
            [&](int a, int b) { return weights_pi(a) > weights_pi(b); });
        MatrixX src_lgr(k_keep, 3), dst_lgr(k_keep, 3);
        for (int i = 0; i < k_keep; ++i) {
            src_lgr.row(i) = src.row(idx[i]);
            dst_lgr.row(i) = dst.row(idx[i]);
        }
        auto res = rigid_transform_3d(src_lgr, dst_lgr, VectorX(), cfg.with_scaling);
        candidate_T.push_back(res.T);
    }

    // Fallback
    if (candidate_T.empty()) {
        auto res = rigid_transform_3d(src, dst, weights_pi, cfg.with_scaling);
        candidate_T.push_back(res.T);
    }
    stats.set("n_candidates", static_cast<int>(candidate_T.size()));

    // Step 3: refinement + selection.
    std::vector<Matrix4> refined_T;
    std::vector<Stats> refined_stats;
    refined_T.reserve(candidate_T.size());
    refined_stats.reserve(candidate_T.size());

    for (auto& T0 : candidate_T) {
        Matrix4 T_ref;
        Stats rs;
        if (cfg.refine_mode == RefineMode::Classic) {
            std::tie(T_ref, rs) = post_refinement(
                T0, src, dst, cfg.refine_iter, cfg.tau_inlier, true, cfg.with_scaling, true);
        } else if (cfg.refine_mode == RefineMode::Progressive) {
            std::tie(T_ref, rs) = progressive_refinement(
                T0, src, dst, cfg.refine_iter,
                cfg.tau_inlier * 2.0f, cfg.tau_inlier * 0.8f,
                WeightSchedule::Annealing, cfg.with_scaling);
        } else {
            std::tie(T_ref, rs) = gnc_robust_refinement(
                T0, src, dst, cfg.tau_inlier, cfg.refine_iter, 1.0f, 0.01f, cfg.with_scaling);
        }
        refined_T.push_back(T_ref);
        refined_stats.push_back(rs);
    }

    // Select the best one.
    VectorX scores;
    VectorX inlier_counts;
    if (cfg.use_confidence_scoring) {
        std::tie(scores, inlier_counts) = use_gpu_backend
            ? confidence_weighted_scoring_gpu(refined_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha, cfg.gpu_device)
            : confidence_weighted_scoring(refined_T, src, dst, SC2_weights, cfg.tau_inlier, cfg.confidence_alpha);
    } else {
        std::tie(scores, inlier_counts) = use_gpu_backend
            ? score_transform_batch_gpu(refined_T, src, dst, cfg.tau_inlier, cfg.metric, cfg.gpu_device)
            : score_transform_batch(refined_T, src, dst, cfg.tau_inlier, cfg.metric);
    }

    Index best_idx = 0;
    scores.maxCoeff(&best_idx);
    Matrix4 best_T = refined_T[best_idx];
    stats.set("selected_idx", static_cast<int>(best_idx));
    stats.set("selected_inliers", static_cast<int>(inlier_counts(best_idx)));

    // merge refine stats
    auto& bs = refined_stats[best_idx];
    for (auto& [k, v] : bs.fvals) stats.fvals[k] = v;
    for (auto& [k, v] : bs.ivals) stats.ivals[k] = v;
    for (auto& [k, v] : bs.svals) stats.svals[k] = v;

    // build result
    TransformResult tr;
    tr.T = best_T;
    Matrix3 sR = best_T.block<3, 3>(0, 0);
    tr.t = best_T.block<3, 1>(0, 3);
    if (cfg.with_scaling) {
        tr.s = sR.col(0).norm();
    } else {
        tr.s = 1.0f;
    }
    tr.R = sR / std::max(tr.s, kEps);
    tr.stats = stats;
    return tr;
}

// enhanced_registration
TransformResult enhanced_registration(
    const MatrixX& src,
    const MatrixX& dst,
    const RegistrationConfig& cfg)
{
    const Index n = src.rows();
    Stats stats;
    stats.set("method", std::string("enhanced"));
    stats.set("n_input", static_cast<int>(n));
    stats.set("classic_mode", cfg.classic_mode ? 1 : 0);
    stats.set("gpu_requested", cfg.use_gpu ? 1 : 0);

    bool with_scaling_rt = cfg.with_scaling;
    RefineMode refine_mode_rt = cfg.refine_mode;
    const bool use_gpu_backend = cfg.use_gpu && gpu_backend_available();

    // Automatic scale mode.
    if (cfg.auto_scale_mode && !cfg.classic_mode && n >= 6) {
        MatrixX SC2_probe = use_gpu_backend
            ? compute_spatial_compatibility_gpu(src, dst, cfg.tau_compat, true, cfg.hard, cfg.radiu_nms, cfg.gpu_device)
            : compute_spatial_compatibility(src, dst, cfg.tau_compat, true, cfg.hard, cfg.radiu_nms);
        auto probe_cliques = find_3cliques_fast(SC2_probe, std::min(cfg.num_pivot, 256), 2);

        // convert to Vector3i for scale estimation
        std::vector<Eigen::Vector3i> clq_v3;
        for (auto& c : probe_cliques) {
            if (c.size() >= 3) clq_v3.push_back(Eigen::Vector3i(c[0], c[1], c[2]));
        }
        auto sd = estimate_scale_consistency_variance(
            src, dst, clq_v3, std::max(1, cfg.scale_probe_cliques));
        auto sm = auto_select_scale_mode(sd, cfg.scale_var_threshold, cfg.scale_mean_dev_threshold);
        with_scaling_rt = sm.use_sim3;
        refine_mode_rt = sm.refine_mode;
        stats.set("auto_scale_branch", sm.branch_name);
    }

    bool use_sim3_anneal = (stats.gets("auto_scale_branch") == "sim3_annealing");

    // Advanced mode
    if (cfg.use_advanced && !cfg.classic_mode) {
        RegistrationConfig adv_cfg = cfg;
        adv_cfg.with_scaling = with_scaling_rt;
        adv_cfg.refine_mode = refine_mode_rt;
        return advanced_registration_impl(src, dst, adv_cfg, stats);
    }

    // Base mode
    MatrixX SC2 = use_gpu_backend
        ? compute_spatial_compatibility_gpu(src, dst, cfg.tau_compat, cfg.use_sc2, cfg.hard, cfg.radiu_nms, cfg.gpu_device)
        : compute_spatial_compatibility(src, dst, cfg.tau_compat, cfg.use_sc2, cfg.hard, cfg.radiu_nms);

    // Classic compatibility mode.
    if (cfg.classic_mode) {
        stats.set("method", std::string("classic_aligned"));
        Matrix4 best_trans = Matrix4::Identity();

        if (n >= 10) {
            auto cliques = use_gpu_backend
                ? find_3cliques_fast_gpu(SC2, cfg.num_pivot, 2, cfg.gpu_device)
                : find_3cliques_fast(SC2, cfg.num_pivot, 2);
            stats.set("n_cliques", static_cast<int>(cliques.size()));

            if (!cliques.empty()) {
                auto hr = use_gpu_backend
                    ? evaluate_clique_hypotheses_batch_gpu(cliques, src, dst, cfg.tau_inlier, with_scaling_rt, cfg.metric, cfg.gpu_device)
                    : evaluate_clique_hypotheses_batch(cliques, src, dst, cfg.tau_inlier, with_scaling_rt, cfg.metric);
                best_trans = hr.best_T;
            } else {
                auto res = rigid_transform_3d(src, dst, VectorX(), with_scaling_rt);
                best_trans = res.T;
            }
        } else {
            auto res = rigid_transform_3d(src, dst, VectorX(), with_scaling_rt);
            best_trans = res.T;
        }

        // Refinement.
        Matrix4 T;
        Stats rs;
        if (use_sim3_anneal) {
            std::tie(T, rs) = progressive_refinement(
                best_trans, src, dst, cfg.refine_iter,
                cfg.tau_inlier * 2.0f, cfg.tau_inlier * 0.8f,
                WeightSchedule::Annealing, with_scaling_rt);
        } else {
            std::tie(T, rs) = post_refinement(
                best_trans, src, dst, cfg.refine_iter,
                cfg.tau_inlier, true, with_scaling_rt, true);
        }
        for (auto& [k, v] : rs.fvals) stats.fvals[k] = v;
        for (auto& [k, v] : rs.ivals) stats.ivals[k] = v;
        for (auto& [k, v] : rs.svals) stats.svals[k] = v;

        TransformResult tr;
        tr.T = T;
        Matrix3 sR = T.block<3, 3>(0, 0);
        tr.t = T.block<3, 1>(0, 3);
        tr.s = with_scaling_rt ? sR.col(0).norm() : 1.0f;
        tr.R = sR / std::max(tr.s, kEps);
        tr.stats = stats;
        return tr;
    }

    // Multi-hypothesis fusion mode
    VectorX weights = power_iteration_weights(SC2);

    std::vector<Matrix4> candidate_T;

    // Clique hypotheses.
    if (cfg.use_clique && n >= 10) {
        auto cliques = use_gpu_backend
            ? find_3cliques_fast_gpu(SC2, cfg.num_pivot, 2, cfg.gpu_device)
            : find_3cliques_fast(SC2, cfg.num_pivot, 2);
        stats.set("n_cliques", static_cast<int>(cliques.size()));

        if (!cliques.empty()) {
            auto hr = use_gpu_backend
                ? evaluate_clique_hypotheses_batch_gpu(cliques, src, dst, cfg.tau_inlier, with_scaling_rt, cfg.metric, cfg.gpu_device)
                : evaluate_clique_hypotheses_batch(cliques, src, dst, cfg.tau_inlier, with_scaling_rt, cfg.metric);

            int k = cfg.use_multi_hypo ? std::min(cfg.num_hypo, static_cast<int>(hr.all_T.size())) : 1;
            std::vector<int> idx(hr.scores.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                [&](int a, int b) { return hr.scores(a) > hr.scores(b); });
            for (int i = 0; i < k; ++i) candidate_T.push_back(hr.all_T[idx[i]]);
        }
    }

    // LGR
    if (cfg.use_lgr && n >= 6) {
        Scalar kp = std::clamp(cfg.lgr_keep_ratio, 0.05f, 1.0f);
        int k_keep = std::max(6, static_cast<int>(std::round(n * kp)));
        k_keep = std::min(k_keep, static_cast<int>(n));

        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k_keep, idx.end(),
            [&](int a, int b) { return weights(a) > weights(b); });
        MatrixX src_lgr(k_keep, 3), dst_lgr(k_keep, 3);
        for (int i = 0; i < k_keep; ++i) {
            src_lgr.row(i) = src.row(idx[i]);
            dst_lgr.row(i) = dst.row(idx[i]);
        }
        auto res = rigid_transform_3d(src_lgr, dst_lgr, VectorX(), with_scaling_rt);
        candidate_T.push_back(res.T);
    }

    // weighted SVD fallback
    {
        auto res = rigid_transform_3d(src, dst, weights, with_scaling_rt);
        candidate_T.push_back(res.T);
    }

    // Refine each hypothesis.
    std::vector<Matrix4> refined_T;
    std::vector<Stats> refined_stats;
    for (auto& T0 : candidate_T) {
        Matrix4 Tr;
        Stats rs;
        if (use_sim3_anneal) {
            std::tie(Tr, rs) = progressive_refinement(
                T0, src, dst, cfg.refine_iter,
                cfg.tau_inlier * 2.0f, cfg.tau_inlier * 0.8f,
                WeightSchedule::Annealing, with_scaling_rt);
        } else {
            std::tie(Tr, rs) = post_refinement(
                T0, src, dst, cfg.refine_iter,
                cfg.tau_inlier, true, with_scaling_rt, true);
        }
        refined_T.push_back(Tr);
        refined_stats.push_back(rs);
    }

    // Select the best one.
    auto [scores, inlier_counts] = use_gpu_backend
        ? score_transform_batch_gpu(refined_T, src, dst, cfg.tau_inlier, cfg.metric, cfg.gpu_device)
        : score_transform_batch(refined_T, src, dst, cfg.tau_inlier, cfg.metric);

    Index best_idx = 0;
    scores.maxCoeff(&best_idx);
    Matrix4 best_T = refined_T[best_idx];
    stats.set("selected_idx", static_cast<int>(best_idx));
    stats.set("selected_inliers", static_cast<int>(inlier_counts(best_idx)));

    auto& bs = refined_stats[best_idx];
    for (auto& [k, v] : bs.fvals) stats.fvals[k] = v;
    for (auto& [k, v] : bs.ivals) stats.ivals[k] = v;

    TransformResult tr;
    tr.T = best_T;
    Matrix3 sR = best_T.block<3, 3>(0, 0);
    tr.t = best_T.block<3, 1>(0, 3);
    tr.s = with_scaling_rt ? sR.col(0).norm() : 1.0f;
    tr.R = sR / std::max(tr.s, kEps);
    tr.stats = stats;
    return tr;
}

// robust_registration
TransformResult robust_registration(
    const MatrixX& src,
    const MatrixX& dst,
    bool   with_scaling,
    Scalar tau_compat,
    Scalar tau_inlier,
    bool   use_sc2_prefilter,
    Scalar filter_ratio,
    int    max_iter)
{
    const Index n = src.rows();
    Stats stats;
    stats.set("method", std::string("robust"));
    stats.set("n_input", static_cast<int>(n));

    MatrixX src_f = src, dst_f = dst;

    if (use_sc2_prefilter && n > 10) {
        MatrixX SC2 = compute_spatial_compatibility(src, dst, tau_compat, true);
        VectorX w = power_iteration_weights(SC2);

        // quantile threshold
        std::vector<Scalar> wv(w.data(), w.data() + w.size());
        auto pos = static_cast<size_t>(filter_ratio * wv.size());
        pos = std::min(pos, wv.size() - 1);
        std::nth_element(wv.begin(), wv.begin() + static_cast<long>(pos), wv.end());
        Scalar threshold = wv[pos];

        std::vector<Index> keep;
        for (Index i = 0; i < n; ++i)
            if (w(i) >= threshold) keep.push_back(i);

        if (static_cast<int>(keep.size()) >= 3) {
            src_f.resize(keep.size(), 3);
            dst_f.resize(keep.size(), 3);
            for (size_t k = 0; k < keep.size(); ++k) {
                src_f.row(k) = src.row(keep[k]);
                dst_f.row(k) = dst.row(keep[k]);
            }
        }
    }

    auto init = rigid_transform_3d(src_f, dst_f, VectorX(), with_scaling);
    auto [T, rs] = post_refinement(init.T, src, dst, max_iter, tau_inlier, true, with_scaling, true);

    TransformResult tr;
    tr.T = T;
    Matrix3 sR = T.block<3, 3>(0, 0);
    tr.t = T.block<3, 1>(0, 3);
    tr.s = with_scaling ? sR.col(0).norm() : 1.0f;
    tr.R = sR / std::max(tr.s, kEps);
    for (auto& [k, v] : rs.fvals) stats.fvals[k] = v;
    for (auto& [k, v] : rs.ivals) stats.ivals[k] = v;
    tr.stats = stats;
    return tr;
}

// ransac_registration
TransformResult ransac_registration(
    const MatrixX& src,
    const MatrixX& dst,
    bool   with_scaling,
    Scalar tau_inlier,
    int    n_iter,
    int    sample_size,
    int    refine_iter,
    unsigned int seed)
{
    const Index n = src.rows();
    Stats stats;
    stats.set("method", std::string("ransac"));
    stats.set("n_input", static_cast<int>(n));

    std::mt19937 rng(seed);
    int best_inliers = 0;
    Matrix4 best_trans = Matrix4::Identity();

    for (int it = 0; it < n_iter; ++it) {
        // random sample
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        for (int k = 0; k < sample_size && k < static_cast<int>(n); ++k) {
            std::uniform_int_distribution<int> dist(k, static_cast<int>(n) - 1);
            std::swap(idx[k], idx[dist(rng)]);
        }
        int ss = std::min(sample_size, static_cast<int>(n));
        MatrixX As(ss, 3), Bs(ss, 3);
        for (int k = 0; k < ss; ++k) {
            As.row(k) = src.row(idx[k]);
            Bs.row(k) = dst.row(idx[k]);
        }

        auto res = rigid_transform_3d(As, Bs, VectorX(), with_scaling);
        // evaluate
        Matrix3 R = res.T.block<3, 3>(0, 0);
        Vector3 t = res.T.block<3, 1>(0, 3);
        int inliers = 0;
        for (Index i = 0; i < n; ++i) {
            Vector3 pred = R * src.row(i).transpose() + t;
            if ((pred - dst.row(i).transpose()).norm() < tau_inlier) ++inliers;
        }

        if (inliers > best_inliers) {
            best_inliers = inliers;
            best_trans = res.T;
            if (best_inliers > static_cast<int>(n * 0.8)) break;
        }
    }

    stats.set("ransac_best_inliers", best_inliers);

    auto [T, rs] = post_refinement(best_trans, src, dst, refine_iter, tau_inlier, true, with_scaling, true);

    TransformResult tr;
    tr.T = T;
    Matrix3 sR = T.block<3, 3>(0, 0);
    tr.t = T.block<3, 1>(0, 3);
    tr.s = with_scaling ? sR.col(0).norm() : 1.0f;
    tr.R = sR / std::max(tr.s, kEps);
    for (auto& [k, v] : rs.fvals) stats.fvals[k] = v;
    for (auto& [k, v] : rs.ivals) stats.ivals[k] = v;
    tr.stats = stats;
    return tr;
}

}  // namespace gram

