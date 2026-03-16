/**
 * Weighted SVD rigid transform solver (Kabsch algorithm).
 */

#include "gram/svd_solver.hpp"

#include <Eigen/SVD>

namespace gram {

RigidResult rigid_transform_3d(
    const MatrixX& A,
    const MatrixX& B,
    const VectorX& weights,
    bool with_scaling)
{
    const Index n = A.rows();
    RigidResult res;

    // Weight processing.
    VectorX w(n);
    if (weights.size() == n) {
        w = weights;
    } else {
        w.setOnes();
    }
    Scalar wsum = w.sum() + 1e-6f;
    w /= wsum;

    // Weighted centroids.
    Vector3 cA = Vector3::Zero();
    Vector3 cB = Vector3::Zero();
    for (Index i = 0; i < n; ++i) {
        cA += w(i) * A.row(i).transpose();
        cB += w(i) * B.row(i).transpose();
    }

    // Remove centroids.
    MatrixX Am = A.rowwise() - cA.transpose();  // (N,3)
    MatrixX Bm = B.rowwise() - cB.transpose();  // (N,3)

    // H = Am^T @ diag(w) @ Bm
    // == Am^T @ (Bm .* w)
    MatrixX wBm = Bm;
    for (Index i = 0; i < n; ++i)
        wBm.row(i) *= w(i);
    Matrix3 H = Am.transpose() * wBm;  // (3,3)

    // SVD
    Eigen::JacobiSVD<Matrix3> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Matrix3 U = svd.matrixU();
    Matrix3 V = svd.matrixV();
    Vector3 S = svd.singularValues();

    // Reflection handling.
    Scalar det = (V * U.transpose()).determinant();
    Matrix3 D = Matrix3::Identity();
    D(2, 2) = (det < 0) ? -1.0f : 1.0f;
    Matrix3 R = V * D * U.transpose();

    // Scale.
    Scalar scale = 1.0f;
    if (with_scaling) {
        // var_A = sum_i w_i * ||Am_i||^2
        Scalar var_A = 0.0f;
        for (Index i = 0; i < n; ++i)
            var_A += w(i) * Am.row(i).squaredNorm();

        Scalar sd = 0.0f;
        for (int k = 0; k < 3; ++k)
            sd += S(k) * D(k, k);
        scale = sd / (var_A + 1e-6f);
    }

    // Translation.
    Vector3 t = cB - scale * R * cA;

    // Build 4x4 transform.
    Matrix4 T = Matrix4::Identity();
    T.block<3, 3>(0, 0) = scale * R;
    T.block<3, 1>(0, 3) = t;

    res.R = R;
    res.t = t;
    res.T = T;
    res.s = scale;
    return res;
}

std::vector<RigidResult> rigid_transform_3d_batch(
    const std::vector<MatrixX>& A_list,
    const std::vector<MatrixX>& B_list,
    bool with_scaling)
{
    std::vector<RigidResult> results;
    results.reserve(A_list.size());
    for (size_t i = 0; i < A_list.size(); ++i) {
        results.push_back(rigid_transform_3d(A_list[i], B_list[i], VectorX(), with_scaling));
    }
    return results;
}

}  // namespace gram

