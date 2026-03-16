#pragma once
/**
 * Post-refinement / progressive refinement / GNC refinement.
 */

#include "gram/types.hpp"

namespace gram {

/**
 * Post-refinement (classic inlier-subset style: weighted SVD on inliers only).
 */
std::pair<Matrix4, Stats> post_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    int    num_iter      = 20,
    Scalar tau_inlier    = 0.1f,
    bool   use_weights   = true,
    bool   with_scaling  = false,
    bool   classic_style = true);

/**
 * Progressive refinement (Innovation 5): threshold annealing + weight annealing.
 */
enum class WeightSchedule { Constant, Annealing, GNCSchedule };

std::pair<Matrix4, Stats> progressive_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    int            num_iter  = 30,
    Scalar         tau_start = 0.2f,
    Scalar         tau_end   = 0.08f,
    WeightSchedule schedule  = WeightSchedule::Annealing,
    bool           with_scaling = false);

/**
 * GNC refinement (Innovation 6).
 */
std::pair<Matrix4, Stats> gnc_robust_refinement(
    const Matrix4& initial_T,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier = 0.1f,
    int    num_iter   = 20,
    Scalar mu_start   = 1.0f,
    Scalar mu_end     = 0.01f,
    bool   with_scaling = false);

}  // namespace gram

