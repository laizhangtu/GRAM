#pragma once
/**
 * Core type definitions for GRAM-Sim3.
 *
 * Based on Eigen3. All matrix computations use float to align with the
 * original Python/PyTorch implementation.
 */

#include <Eigen/Core>
#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace gram {

// Basic type aliases
using Scalar   = float;
using MatrixX  = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VectorX  = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
using Matrix3  = Eigen::Matrix<Scalar, 3, 3>;
using Matrix4  = Eigen::Matrix<Scalar, 4, 4>;
using Vector3  = Eigen::Matrix<Scalar, 3, 1>;
using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VectorXd = Eigen::Matrix<double, Eigen::Dynamic, 1>;

using Index = Eigen::Index;

constexpr Scalar kEps = 1e-8f;

// Statistics container
struct Stats {
    std::map<std::string, double>      fvals;   // float values
    std::map<std::string, int>         ivals;   // int values
    std::map<std::string, std::string> svals;   // string values
    std::map<std::string, std::vector<double>> vvals; // vector values

    void set(const std::string& k, double v)             { fvals[k] = v; }
    void set(const std::string& k, int v)                { ivals[k] = v; }
    void set(const std::string& k, const std::string& v) { svals[k] = v; }
    void set(const std::string& k, const std::vector<double>& v) { vvals[k] = v; }

    double      getf(const std::string& k, double def = 0.0) const { auto it = fvals.find(k); return it != fvals.end() ? it->second : def; }
    int         geti(const std::string& k, int def = 0)      const { auto it = ivals.find(k); return it != ivals.end() ? it->second : def; }
    std::string gets(const std::string& k, const std::string& def = "") const { auto it = svals.find(k); return it != svals.end() ? it->second : def; }
};

// Transform result
struct TransformResult {
    Matrix4 T   = Matrix4::Identity();
    Matrix3 R   = Matrix3::Identity();
    Vector3 t   = Vector3::Zero();
    Scalar  s   = 1.0f;
    Stats   stats;
};

// Configuration parameters
enum class Metric { IN, MAE, MSE };
enum class RefineMode { Classic, Progressive, GNC };
enum class FusionMode { Sum, Max, Adaptive };

struct RegistrationConfig {
    bool       with_scaling       = false;
    Scalar     tau_compat         = 0.1f;
    Scalar     tau_inlier         = 0.1f;
    bool       use_gpu            = true;
    int        gpu_device         = 0;
    bool       use_sc2            = true;
    bool       use_clique         = true;
    int        num_pivot          = 100;
    int        refine_iter        = 20;
    bool       use_lgr            = true;
    bool       use_multi_hypo     = true;
    Metric     metric             = Metric::IN;
    bool       hard               = true;
    Scalar     radiu_nms          = 0.15f;
    int        num_hypo           = 8;
    Scalar     lgr_keep_ratio     = 0.3f;
    bool       classic_mode       = false;

    // Advanced options
    bool       use_advanced           = true;
    bool       use_multiscale         = true;
    bool       use_4clique            = true;
    bool       use_confidence_scoring = true;
    RefineMode refine_mode            = RefineMode::Progressive;
    Scalar     confidence_alpha       = 0.6f;
    bool       use_hybrid             = false;

    // Automatic scale mode
    bool       auto_scale_mode        = false;
    Scalar     scale_var_threshold    = 2e-3f;
    int        scale_probe_cliques    = 12;
    Scalar     scale_mean_dev_threshold = 0.03f;
};

}  // namespace gram

