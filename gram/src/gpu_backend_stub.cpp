#include "gram/gpu_backend.hpp"

namespace gram {

bool gpu_backend_available() {
    return false;
}

MatrixX compute_spatial_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau,
    bool use_sc2,
    bool hard,
    Scalar radiu_nms,
    int) {
    return compute_spatial_compatibility(src, dst, tau, use_sc2, hard, radiu_nms);
}

std::pair<MatrixX, VectorX> compute_multiscale_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Scalar>& tau_list,
    Scalar radiu_nms,
    FusionMode fusion,
    int) {
    return compute_multiscale_compatibility(src, dst, tau_list, radiu_nms, fusion);
}

std::vector<Clique> find_3cliques_fast_gpu(
    const MatrixX& SC2,
    int num_pivot,
    int top_k,
    int) {
    return find_3cliques_fast(SC2, num_pivot, top_k);
}

HypothesisResult evaluate_clique_hypotheses_batch_gpu(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    bool with_scaling,
    Metric metric,
    int) {
    return evaluate_clique_hypotheses_batch(cliques, src, dst, tau_inlier, with_scaling, metric);
}

std::pair<VectorX, VectorX> score_transform_batch_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    Metric metric,
    int) {
    return score_transform_batch(T_list, src, dst, tau_inlier, metric);
}

std::pair<VectorX, VectorX> confidence_weighted_scoring_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    const VectorX& SC2_weights,
    Scalar tau_inlier,
    Scalar alpha,
    int) {
    return confidence_weighted_scoring(T_list, src, dst, SC2_weights, tau_inlier, alpha);
}

}  // namespace gram
