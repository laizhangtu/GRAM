#pragma once
/**
 * Clique hypothesis generation
 *
 * Supports 3-clique search, hierarchical 4/5-clique extension, and
 * batched hypothesis evaluation.
 */

#include "gram/types.hpp"
#include "gram/svd_solver.hpp"

#include <tuple>

namespace gram {

// Each clique stores a list of correspondence indices.
using Clique = std::vector<int>;

/**
 * Fast 3-clique search.
 *
 * @param SC2 (N,N) second-order compatibility matrix
 * @param num_pivot number of pivot pairs
 * @param top_k number of third-point expansions per pivot
 * @return list of cliques, each containing 3 indices
 */
std::vector<Clique> find_3cliques_fast(
    const MatrixX& SC2,
    int num_pivot = 100,
    int top_k     = 2);

/**
 * Hierarchical hypothesis generation (Innovation 3).
 *
 * @return {3-cliques, larger_cliques_list}
 */
std::pair<std::vector<Clique>, std::vector<std::vector<Clique>>>
find_hierarchical_cliques(
    const MatrixX& SC2,
    int  num_pivot        = 200,
    bool extend_to_4      = true,
    bool extend_to_5      = false);

/**
 * Extend existing cliques to a larger target size.
 */
std::vector<Clique> extend_cliques_to_k(
    const MatrixX& SC2,
    const std::vector<Clique>& cliques,
    int target_size);

/**
 * Evaluate clique hypotheses in batch.
 *
 * @return {best_T (4x4), best_inliers, all_T_list}
 */
struct HypothesisResult {
    Matrix4              best_T;
    int                  best_inliers = 0;
    std::vector<Matrix4> all_T;
    VectorX              scores;
    VectorX              inlier_counts;
};

HypothesisResult evaluate_clique_hypotheses_batch(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier   = 0.1f,
    bool   with_scaling = false,
    Metric metric       = Metric::IN);

/**
 * Score a batch of candidate transforms.
 *
 * @return {scores, inlier_counts}
 */
std::pair<VectorX, VectorX> score_transform_batch(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    Metric metric = Metric::IN);

/**
 * Confidence-weighted scoring (Innovation 4).
 */
std::pair<VectorX, VectorX> confidence_weighted_scoring(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    const VectorX& SC2_weights,
    Scalar tau_inlier,
    Scalar alpha = 0.5f);

}  // namespace gram

