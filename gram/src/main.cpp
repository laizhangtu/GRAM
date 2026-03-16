/**
 * GRAM-Sim3 C++ Demo
 *
 * Generates synthetic data and tests all registration methods.
 */

#include "gram/registration.hpp"
#include "gram/eval.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

using namespace gram;

// Helper: load (N,3) text file
static MatrixX load_txt(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "Cannot open: " << path << "\n";
        return MatrixX();
    }
    std::vector<Scalar> data;
    std::string line;
    int cols = 0, rows = 0;
    while (std::getline(ifs, line)) {
        std::istringstream ss(line);
        Scalar v;
        int c = 0;
        while (ss >> v) { data.push_back(v); ++c; }
        if (c > 0) {
            if (cols == 0) cols = c;
            ++rows;
        }
    }
    if (rows == 0 || cols == 0) return MatrixX();

    MatrixX M(rows, cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            M(i, j) = data[i * cols + j];
    return M;
}

// Helper: synthetic data generation
static void make_synthetic(
    int n, Scalar outlier_ratio, Scalar scale_gt,
    const Matrix3& R_gt, const Vector3& t_gt,
    MatrixX& src_out, MatrixX& dst_out,
    std::mt19937& rng)
{
    std::normal_distribution<Scalar> gauss(0, 0.5f);
    std::normal_distribution<Scalar> noise(0, 0.01f);
    std::uniform_real_distribution<Scalar> outlier(-2.0f, 2.0f);

    src_out.resize(n, 3);
    dst_out.resize(n, 3);
    for (int i = 0; i < n; ++i) {
        Vector3 p(gauss(rng), gauss(rng), gauss(rng));
        src_out.row(i) = p.transpose();
        Vector3 q = scale_gt * R_gt * p + t_gt + Vector3(noise(rng), noise(rng), noise(rng));
        dst_out.row(i) = q.transpose();
    }

    int n_out = static_cast<int>(n * outlier_ratio);
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    for (int k = 0; k < n_out; ++k)
        for (int d = 0; d < 3; ++d)
            dst_out(idx[k], d) = outlier(rng);
}

// Helper: timer
struct Timer {
    std::chrono::high_resolution_clock::time_point t0;
    void start() { t0 = std::chrono::high_resolution_clock::now(); }
    double elapsed_ms() const {
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

// Main function
int main(int argc, char** argv) {
    // Ground-truth transform.
    Matrix3 R_gt;
    R_gt << 0.866f, -0.5f, 0.0f,
            0.5f,  0.866f, 0.0f,
            0.0f,  0.0f,   1.0f;
    Vector3 t_gt(0.5f, -0.3f, 0.2f);

    const int n = 1000;
    const Scalar outlier_ratio = 0.6f;

    std::mt19937 rng(42);

    // Mode 1: synthetic data (no scale)
    {
        MatrixX src, dst;
        make_synthetic(n, outlier_ratio, 1.0f, R_gt, t_gt, src, dst, rng);

        std::printf("======================================================================\n");
        std::printf("Test: %d pts, %.0f%% outlier, no scale\n", n, outlier_ratio * 100);
        std::printf("======================================================================\n");

        // enhanced
        {
            Timer tm; tm.start();
            RegistrationConfig cfg;
            cfg.tau_compat = 0.1f;
            cfg.tau_inlier = 0.1f;
            auto res = enhanced_registration(src, dst, cfg);
            double ms = tm.elapsed_ms();
            double re = rotation_error_deg(res.R, R_gt);
            double te = translation_error(res.t, t_gt);
            std::printf("[enhanced]   RE: %.3f deg, TE: %.4f, time: %.1fms, inliers: %d\n",
                        re, te, ms, res.stats.geti("num_inliers"));
        }

        // classic compatibility mode
        {
            Timer tm; tm.start();
            RegistrationConfig cfg;
            cfg.tau_compat = 0.1f;
            cfg.tau_inlier = 0.1f;
            cfg.classic_mode = true;
            cfg.use_advanced = false;
            auto res = enhanced_registration(src, dst, cfg);
            double ms = tm.elapsed_ms();
            double re = rotation_error_deg(res.R, R_gt);
            double te = translation_error(res.t, t_gt);
            std::printf("[classic]    RE: %.3f deg, TE: %.4f, time: %.1fms, inliers: %d\n",
                        re, te, ms, res.stats.geti("num_inliers"));
        }

        // robust
        {
            Timer tm; tm.start();
            auto res = robust_registration(src, dst, false, 0.1f, 0.1f, true, 0.2f, 30);
            double ms = tm.elapsed_ms();
            double re = rotation_error_deg(res.R, R_gt);
            double te = translation_error(res.t, t_gt);
            std::printf("[robust]     RE: %.3f deg, TE: %.4f, time: %.1fms, inliers: %d\n",
                        re, te, ms, res.stats.geti("num_inliers"));
        }

        // ransac
        {
            Timer tm; tm.start();
            auto res = ransac_registration(src, dst, false, 0.1f, 1000, 3, 20, 42);
            double ms = tm.elapsed_ms();
            double re = rotation_error_deg(res.R, R_gt);
            double te = translation_error(res.t, t_gt);
            std::printf("[ransac]     RE: %.3f deg, TE: %.4f, time: %.1fms, inliers: %d\n",
                        re, te, ms, res.stats.geti("num_inliers"));
        }
    }

    // Mode 2: with scale
    {
        Scalar s_gt = 1.3f;
        MatrixX src, dst;
        make_synthetic(n, outlier_ratio, s_gt, R_gt, t_gt, src, dst, rng);

        std::printf("\n======================================================================\n");
        std::printf("Test: %d pts, %.0f%% outlier, scale=%.2f\n", n, outlier_ratio * 100, s_gt);
        std::printf("======================================================================\n");

        Timer tm; tm.start();
        RegistrationConfig cfg;
        cfg.with_scaling = true;
        cfg.tau_compat = 0.1f;
        cfg.tau_inlier = 0.1f;
        auto res = enhanced_registration(src, dst, cfg);
        double ms = tm.elapsed_ms();
        double re = rotation_error_deg(res.R, R_gt);
        double te = translation_error(res.t, t_gt);
        auto [se_abs, se_rel] = scale_error(res.s, s_gt);
        std::printf("[enhanced+scale] RE: %.3f deg, TE: %.4f, |ds|: %.4f (%.2f%%), s=%.4f, time: %.1fms\n",
                    re, te, se_abs, se_rel * 100, res.s, ms);
    }

    // Mode 3: load from files
    if (argc >= 4) {
        std::string src_path = argv[1];
        std::string dst_path = argv[2];
        std::string trans_path = argv[3];

        MatrixX src = load_txt(src_path);
        MatrixX dst = load_txt(dst_path);
        MatrixX gt_T = load_txt(trans_path);

        if (src.rows() > 0 && dst.rows() > 0) {
            std::printf("\n======================================================================\n");
            std::printf("File test: %s  (%lld pts)\n", src_path.c_str(), static_cast<long long>(src.rows()));
            std::printf("======================================================================\n");

            Timer tm; tm.start();
            RegistrationConfig cfg;
            cfg.tau_compat = 0.06f;
            cfg.tau_inlier = 0.6f;
            auto res = enhanced_registration(src, dst, cfg);
            double ms = tm.elapsed_ms();

            if (gt_T.rows() == 4 && gt_T.cols() == 4) {
                Matrix3 R_gt2 = gt_T.block<3, 3>(0, 0);
                Vector3 t_gt2 = gt_T.block<3, 1>(0, 3);
                double re = rotation_error_deg(res.R, R_gt2);
                double te = translation_error(res.t, t_gt2);
                std::printf("[enhanced] RE: %.3f deg, TE: %.4f, time: %.1fms, inliers: %d\n",
                            re, te, ms, res.stats.geti("num_inliers"));
            } else {
                std::printf("[enhanced] time: %.1fms, inliers: %d\n",
                            ms, res.stats.geti("num_inliers"));
            }
        }
    }

    return 0;
}

