#pragma once
/**
 * Weighted SVD rigid transform solver (Kabsch algorithm).
 *
 * Supports optional scale estimation (Sim(3)).
 */

#include "gram/types.hpp"

namespace gram {

struct RigidResult {
    Matrix3 R = Matrix3::Identity();
    Vector3 t = Vector3::Zero();
    Matrix4 T = Matrix4::Identity();
    Scalar  s = 1.0f;
};

/**
 * Solve one weighted SVD problem for R, t, s.
 *
 * @param A (N,3) source points
 * @param B (N,3) target points
 * @param weights (N,1) or empty -> uniform weights
 * @param with_scaling whether to estimate scale
 */
RigidResult rigid_transform_3d(
    const MatrixX& A,
    const MatrixX& B,
    const VectorX& weights = VectorX(),
    bool with_scaling = false);

/**
 * Batched SVD: solve multiple (A_i, B_i) pairs.
 *
 * @param A_list  vector of (Ni, 3)
 * @param B_list  vector of (Ni, 3)
 * @return vector<RigidResult>
 */
std::vector<RigidResult> rigid_transform_3d_batch(
    const std::vector<MatrixX>& A_list,
    const std::vector<MatrixX>& B_list,
    bool with_scaling = false);

}  // namespace gram

