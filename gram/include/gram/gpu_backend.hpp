#pragma once

#include "gram/clique.hpp"
#include "gram/spatial_compat.hpp"

#ifdef GRAM_WITH_TORCH
#include <torch/torch.h>
#endif

namespace gram {

bool gpu_backend_available();

#ifdef GRAM_WITH_TORCH
/**
 * Zero-copy tensor-based registration.
 * src, dst are [N,3] float tensors (can be on CPU or GPU).
 * Avoids all Eigen<->Tensor conversion overhead in the hot path.
 */
TransformResult enhanced_registration_tensor(
    torch::Tensor src,
    torch::Tensor dst,
    const RegistrationConfig& cfg = {});
#endif

MatrixX compute_spatial_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau = 0.1f,
    bool use_sc2 = true,
    bool hard = true,
    Scalar radiu_nms = -1.0f,
    int gpu_device = 0);

std::pair<MatrixX, VectorX> compute_multiscale_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Scalar>& tau_list = {0.008f, 0.012f, 0.02f, 0.03f},
    Scalar radiu_nms = 0.15f,
    FusionMode fusion = FusionMode::Adaptive,
    int gpu_device = 0);

std::vector<Clique> find_3cliques_fast_gpu(
    const MatrixX& SC2,
    int num_pivot = 100,
    int top_k = 2,
    int gpu_device = 0);

HypothesisResult evaluate_clique_hypotheses_batch_gpu(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier = 0.1f,
    bool with_scaling = false,
    Metric metric = Metric::IN,
    int gpu_device = 0);

std::pair<VectorX, VectorX> score_transform_batch_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    Metric metric = Metric::IN,
    int gpu_device = 0);

std::pair<VectorX, VectorX> confidence_weighted_scoring_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    const VectorX& SC2_weights,
    Scalar tau_inlier,
    Scalar alpha = 0.5f,
    int gpu_device = 0);

}  // namespace gram
