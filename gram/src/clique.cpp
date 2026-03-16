/**
 * Clique hypothesis generation and evaluation.
 */

#include "gram/clique.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace gram {

// Fast 3-clique search
std::vector<Clique> find_3cliques_fast(
    const MatrixX& SC2,
    int num_pivot,
    int top_k)
{
    const Index n = SC2.rows();
    if (n < 3) return {};

    // Upper triangle -> flattened scores and indices.
    struct Edge { Scalar val; int i, j; };
    std::vector<Edge> edges;
    edges.reserve(n * (n - 1) / 2);
    for (Index i = 0; i < n; ++i)
        for (Index j = i + 1; j < n; ++j)
            edges.push_back({SC2(i, j), static_cast<int>(i), static_cast<int>(j)});

    // top pivot pairs
    int np = std::min(num_pivot, static_cast<int>(edges.size()));
    std::partial_sort(edges.begin(), edges.begin() + np, edges.end(),
                      [](const Edge& a, const Edge& b) { return a.val > b.val; });

    std::vector<Clique> cliques;
    cliques.reserve(np * top_k);

    for (int p = 0; p < np; ++p) {
        int pi = edges[p].i;
        int pj = edges[p].j;

        // score for each candidate third point
        struct Cand { Scalar score; int idx; };
        std::vector<Cand> cands;
        cands.reserve(n);
        for (Index k = 0; k < n; ++k) {
            if (k == pi || k == pj) continue;
            if (SC2(pi, k) <= 0 || SC2(pj, k) <= 0) continue;
            cands.push_back({SC2(pi, k) + SC2(pj, k), static_cast<int>(k)});
        }

        int nk = std::min(top_k, static_cast<int>(cands.size()));
        if (nk <= 0) continue;
        std::partial_sort(cands.begin(), cands.begin() + nk, cands.end(),
                          [](const Cand& a, const Cand& b) { return a.score > b.score; });

        for (int ki = 0; ki < nk; ++ki) {
            cliques.push_back({pi, pj, cands[ki].idx});
        }
    }
    return cliques;
}

// Extend to larger cliques
std::vector<Clique> extend_cliques_to_k(
    const MatrixX& SC2,
    const std::vector<Clique>& cliques,
    int target_size)
{
    if (cliques.empty()) return {};
    const int current_size = static_cast<int>(cliques[0].size());
    if (target_size <= current_size) return cliques;

    const Index n = SC2.rows();
    int max_cl = std::min(static_cast<int>(cliques.size()), 500);

    std::vector<Clique> extended;
    extended.reserve(max_cl);

    for (int ci = 0; ci < max_cl; ++ci) {
        const auto& clq = cliques[ci];

        // find compatible candidates
        Scalar best_score = -1;
        int best_k = -1;
        for (Index k = 0; k < n; ++k) {
            bool in_clique = false;
            Scalar score = 0;
            for (int c : clq) {
                if (k == c) { in_clique = true; break; }
                if (SC2(c, k) <= 0) { score = -1; break; }
                score += SC2(c, k);
            }
            if (in_clique || score <= 0) continue;
            if (score > best_score) { best_score = score; best_k = static_cast<int>(k); }
        }

        if (best_k >= 0) {
            Clique ext = clq;
            ext.push_back(best_k);
            extended.push_back(std::move(ext));
        }
    }

    // recurse if needed
    if (!extended.empty() && static_cast<int>(extended[0].size()) < target_size) {
        return extend_cliques_to_k(SC2, extended, target_size);
    }
    return extended;
}

// Hierarchical hypotheses
std::pair<std::vector<Clique>, std::vector<std::vector<Clique>>>
find_hierarchical_cliques(
    const MatrixX& SC2,
    int  num_pivot,
    bool extend_to_4,
    bool extend_to_5)
{
    auto cliques_3 = find_3cliques_fast(SC2, num_pivot, 2);
    std::vector<std::vector<Clique>> larger;

    if (extend_to_4 && !cliques_3.empty()) {
        auto c4 = extend_cliques_to_k(SC2, cliques_3, 4);
        if (!c4.empty()) larger.push_back(std::move(c4));
    }
    if (extend_to_5 && !larger.empty() && !larger[0].empty()) {
        auto c5 = extend_cliques_to_k(SC2, larger[0], 5);
        if (!c5.empty()) larger.push_back(std::move(c5));
    }
    return {cliques_3, larger};
}

// Internal: extract clique submatrices and solve transforms
static void _extract_and_solve(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    bool with_scaling,
    std::vector<Matrix4>& T_list)
{
    T_list.resize(cliques.size());
    for (size_t ci = 0; ci < cliques.size(); ++ci) {
        const auto& c = cliques[ci];
        int cs = static_cast<int>(c.size());
        MatrixX A(cs, 3), B(cs, 3);
        for (int k = 0; k < cs; ++k) {
            A.row(k) = src.row(c[k]);
            B.row(k) = dst.row(c[k]);
        }
        auto res = rigid_transform_3d(A, B, VectorX(), with_scaling);
        T_list[ci] = res.T;
    }
}

// Scoring
static void _compute_residuals(
    const Matrix4& T,
    const MatrixX& src,
    const MatrixX& dst,
    VectorX& residuals)
{
    const Index n = src.rows();
    Matrix3 R = T.block<3, 3>(0, 0);
    Vector3 t = T.block<3, 1>(0, 3);
    residuals.resize(n);
    for (Index i = 0; i < n; ++i) {
        Vector3 pred = R * src.row(i).transpose() + t;
        residuals(i) = (pred - dst.row(i).transpose()).norm();
    }
}

std::pair<VectorX, VectorX> score_transform_batch(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    Metric metric)
{
    const int C = static_cast<int>(T_list.size());
    const Index n = src.rows();
    VectorX scores(C), inlier_counts(C);

    for (int ci = 0; ci < C; ++ci) {
        VectorX res;
        _compute_residuals(T_list[ci], src, dst, res);

        int inliers = 0;
        Scalar score = 0;
        for (Index i = 0; i < n; ++i) {
            if (res(i) < tau_inlier) {
                ++inliers;
                if (metric == Metric::IN) {
                    score += 1.0f;
                } else if (metric == Metric::MAE) {
                    score += std::max(0.0f, (tau_inlier - res(i)) / std::max(tau_inlier, kEps));
                } else { // MSE
                    Scalar d = std::max(0.0f, tau_inlier - res(i));
                    score += (d * d) / std::max(tau_inlier * tau_inlier, kEps);
                }
            }
        }
        scores(ci) = score;
        inlier_counts(ci) = static_cast<Scalar>(inliers);
    }
    return {scores, inlier_counts};
}

// Batched hypothesis evaluation
HypothesisResult evaluate_clique_hypotheses_batch(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    bool   with_scaling,
    Metric metric)
{
    HypothesisResult hr;

    if (cliques.empty()) {
        auto res = rigid_transform_3d(src, dst, VectorX(), with_scaling);
        hr.best_T = res.T;
        hr.best_inliers = 0;
        hr.all_T.push_back(res.T);
        return hr;
    }

    _extract_and_solve(cliques, src, dst, with_scaling, hr.all_T);
    auto [scores, inlier_counts] = score_transform_batch(hr.all_T, src, dst, tau_inlier, metric);
    hr.scores = scores;
    hr.inlier_counts = inlier_counts;

    Index best_idx = 0;
    scores.maxCoeff(&best_idx);
    hr.best_T = hr.all_T[best_idx];
    hr.best_inliers = static_cast<int>(inlier_counts(best_idx));
    return hr;
}

// Confidence-weighted scoring
std::pair<VectorX, VectorX> confidence_weighted_scoring(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    const VectorX& SC2_weights,
    Scalar tau_inlier,
    Scalar alpha)
{
    const int C = static_cast<int>(T_list.size());
    const Index n = src.rows();
    Scalar wsum = SC2_weights.sum() + kEps;

    VectorX scores(C), inlier_counts(C);

    for (int ci = 0; ci < C; ++ci) {
        VectorX res;
        _compute_residuals(T_list[ci], src, dst, res);

        int inliers = 0;
        Scalar weighted = 0;
        for (Index i = 0; i < n; ++i) {
            if (res(i) < tau_inlier) {
                ++inliers;
                weighted += SC2_weights(i);
            }
        }
        Scalar norm_count = static_cast<Scalar>(inliers) / static_cast<Scalar>(n);
        Scalar norm_weighted = weighted / wsum;
        scores(ci) = alpha * norm_count + (1 - alpha) * norm_weighted;
        inlier_counts(ci) = static_cast<Scalar>(inliers);
    }
    return {scores, inlier_counts};
}

}  // namespace gram

