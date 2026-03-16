#pragma once
/**
 * Unified registration entry points.
 */

#include "gram/types.hpp"

namespace gram {

/**
 * Main interface for enhanced registration.
 */
TransformResult enhanced_registration(
    const MatrixX& src,
    const MatrixX& dst,
    const RegistrationConfig& cfg = {});

/**
 * Robust registration (SC2 prefilter + IRLS).
 */
TransformResult robust_registration(
    const MatrixX& src,
    const MatrixX& dst,
    bool   with_scaling       = false,
    Scalar tau_compat         = 0.1f,
    Scalar tau_inlier         = 0.1f,
    bool   use_sc2_prefilter  = true,
    Scalar filter_ratio       = 0.2f,
    int    max_iter           = 30);

/**
 * Parallel RANSAC registration.
 */
TransformResult ransac_registration(
    const MatrixX& src,
    const MatrixX& dst,
    bool   with_scaling = false,
    Scalar tau_inlier   = 0.1f,
    int    n_iter       = 1000,
    int    sample_size  = 3,
    int    refine_iter  = 20,
    unsigned int seed   = 42);

}  // namespace gram

