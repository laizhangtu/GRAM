#pragma once
/**
 * Spatial compatibility computation.
 *
 * Includes first/second-order compatibility, multi-scale pyramid,
 * adaptive thresholding, and power-iteration weights.
 */

#include "gram/types.hpp"

namespace gram {

// Pairwise Euclidean distance matrix D(i,j) = ||pts(i)-pts(j)||.
MatrixX pairwise_distance(const MatrixX& pts);

/**
 * Spatial compatibility matrix (SC / SC2).
 *
 * @param src (N,3) source correspondences
 * @param dst (N,3) target correspondences
 * @param tau length-consistency threshold
 * @param use_sc2 whether to compute second-order compatibility (SC2 = SC @ SC .* SC)
 * @param hard hard threshold (true) or soft kernel
 * @param radiu_nms NMS radius (disabled when <= 0)
 */
MatrixX compute_spatial_compatibility(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau       = 0.1f,
    bool   use_sc2   = true,
    bool   hard      = true,
    Scalar radiu_nms = -1.0f);

/**
 * Multi-scale spatial compatibility pyramid (Innovation 1).
 *
 * @return {SC2_fused (N,N), scale_weights (len)}
 */
std::pair<MatrixX, VectorX> compute_multiscale_compatibility(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Scalar>& tau_list = {0.008f, 0.012f, 0.02f, 0.03f},
    Scalar     radiu_nms  = 0.15f,
    FusionMode fusion     = FusionMode::Adaptive);

/**
 * Adaptive threshold estimation (Innovation 2).
 */
Scalar compute_adaptive_tau(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar target_density = 0.15f,
    Scalar min_tau = 0.005f,
    Scalar max_tau = 0.05f);

/**
 * Power iteration for principal eigenvector -> normalized weights.
 */
VectorX power_iteration_weights(
    const MatrixX& M,
    int   num_iter = 10,
    Scalar eps     = 1e-6f);

/**
 * Scale-consistency variance estimation.
 */
struct ScaleDiag {
    double mean_scale = 1.0;
    double scale_var  = std::numeric_limits<double>::infinity();
    double scale_std  = std::numeric_limits<double>::infinity();
    int    num_scales = 0;
};

ScaleDiag estimate_scale_consistency_variance(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Eigen::Vector3i>& cliques,  // (M,3) each entry = 3 indices
    int max_cliques = 12);

/**
 * Automatically select scale mode.
 * @return {use_sim3, refine_mode, branch_name}
 */
struct ScaleModeResult {
    bool        use_sim3;
    RefineMode  refine_mode;
    std::string branch_name;
};

ScaleModeResult auto_select_scale_mode(
    const ScaleDiag& diag,
    Scalar var_threshold        = 2e-3f,
    Scalar mean_dev_threshold   = 0.03f,
    int    min_scales           = 3);

}  // namespace gram

