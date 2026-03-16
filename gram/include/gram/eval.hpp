#pragma once
/**
 * Evaluation utilities.
 */

#include "gram/types.hpp"

namespace gram {

/// Rotation error (angle in degrees).
double rotation_error_deg(const Matrix3& R_hat, const Matrix3& R_gt);

/// Translation error (L2 norm).
double translation_error(const Vector3& t_hat, const Vector3& t_gt);

/// Scale error {absolute, relative}.
std::pair<double, double> scale_error(Scalar s_hat, Scalar s_gt);

}  // namespace gram

