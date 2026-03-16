/**
 * Evaluation utilities.
 */

#include "gram/eval.hpp"

#include <algorithm>
#include <cmath>

namespace gram {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

double rotation_error_deg(const Matrix3& R_hat, const Matrix3& R_gt) {
    double cos_theta = ((R_hat.transpose().cast<double>() * R_gt.cast<double>()).trace() - 1.0) / 2.0;
    cos_theta = std::clamp(cos_theta, -1.0, 1.0);
    return std::acos(cos_theta) * 180.0 / kPi;
}

double translation_error(const Vector3& t_hat, const Vector3& t_gt) {
    return (t_hat.cast<double>() - t_gt.cast<double>()).norm();
}

std::pair<double, double> scale_error(Scalar s_hat, Scalar s_gt) {
    double abs_err = std::abs(static_cast<double>(s_hat) - static_cast<double>(s_gt));
    double rel_err = abs_err / (std::abs(static_cast<double>(s_gt)) + 1e-12);
    return {abs_err, rel_err};
}

}  // namespace gram

