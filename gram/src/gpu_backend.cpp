#include "gram/gpu_backend.hpp"
#include "gram/refinement.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstring>
#include <numeric>

namespace gram {
namespace {

using torch::indexing::Slice;

torch::Device make_device(int gpu_device) {
    return torch::Device(torch::kCUDA, gpu_device);
}

torch::Tensor matrixx_to_tensor(const MatrixX& matrix, const torch::Device& device) {
    auto cpu = torch::from_blob(
        const_cast<Scalar*>(matrix.data()),
        {matrix.rows(), matrix.cols()},
        torch::TensorOptions().dtype(torch::kFloat32));
    return cpu.clone().to(device);
}

torch::Tensor vectorx_to_tensor(const VectorX& vector, const torch::Device& device) {
    auto cpu = torch::from_blob(
        const_cast<Scalar*>(vector.data()),
        {vector.size()},
        torch::TensorOptions().dtype(torch::kFloat32));
    return cpu.clone().to(device);
}

MatrixX tensor_to_matrixx(const torch::Tensor& tensor) {
    auto cpu = tensor.to(torch::kCPU).contiguous();
    MatrixX result(cpu.size(0), cpu.size(1));
    std::memcpy(result.data(), cpu.data_ptr<float>(), static_cast<size_t>(cpu.numel()) * sizeof(float));
    return result;
}

VectorX tensor_to_vectorx(const torch::Tensor& tensor) {
    auto cpu = tensor.to(torch::kCPU).contiguous().view({-1});
    VectorX result(cpu.size(0));
    std::memcpy(result.data(), cpu.data_ptr<float>(), static_cast<size_t>(cpu.numel()) * sizeof(float));
    return result;
}

std::vector<Matrix4> tensor_to_matrix4_list(const torch::Tensor& tensor) {
    auto cpu = tensor.to(torch::kCPU).contiguous();
    const int count = static_cast<int>(cpu.size(0));
    std::vector<Matrix4> out(count, Matrix4::Identity());
    auto acc = cpu.accessor<float, 3>();
    for (int index = 0; index < count; ++index) {
        Matrix4 matrix = Matrix4::Zero();
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                matrix(row, col) = acc[index][row][col];
            }
        }
        out[index] = matrix;
    }
    return out;
}

torch::Tensor matrix4_list_to_tensor(const std::vector<Matrix4>& matrices, const torch::Device& device) {
    auto cpu = torch::empty({static_cast<int64_t>(matrices.size()), 4, 4}, torch::TensorOptions().dtype(torch::kFloat32));
    auto acc = cpu.accessor<float, 3>();
    for (size_t index = 0; index < matrices.size(); ++index) {
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                acc[index][row][col] = matrices[index](row, col);
            }
        }
    }
    return cpu.to(device);
}

torch::Tensor build_mask(const torch::Tensor& src_dist, const torch::Tensor& dst_dist, Scalar radiu_nms) {
    auto options = src_dist.options().dtype(torch::kBool);
    auto eye_mask = torch::eye(src_dist.size(0), options).to(src_dist.device());
    if (radiu_nms > 0) {
        auto nms_mask = (src_dist + dst_dist) <= radiu_nms;
        return nms_mask | eye_mask;
    }
    return eye_mask;
}

torch::Tensor compute_pairwise_cross_dist(const torch::Tensor& src, const torch::Tensor& dst) {
    auto src_dist = torch::norm(src.unsqueeze(1) - src.unsqueeze(0), 2, -1);
    auto dst_dist = torch::norm(dst.unsqueeze(1) - dst.unsqueeze(0), 2, -1);
    return torch::abs(src_dist - dst_dist);
}

torch::Tensor compute_compatibility_from_cross_dist(
    const torch::Tensor& cross_dist,
    const torch::Tensor& mask,
    Scalar tau,
    bool use_sc2,
    bool hard) {
    torch::Tensor compatibility;
    if (hard) {
        compatibility = (cross_dist < tau).to(torch::kFloat32);
    } else {
        compatibility = torch::relu(1.0f - torch::pow(cross_dist / tau, 2));
    }
    compatibility.masked_fill_(mask, 0);
    if (use_sc2) {
        return torch::matmul(compatibility, compatibility) * compatibility;
    }
    return compatibility;
}

torch::Tensor integrate_transform(const torch::Tensor& R, const torch::Tensor& t, const torch::Tensor& scale) {
    const auto batch_size = R.size(0);
    auto trans = torch::eye(4, R.options()).unsqueeze(0).repeat({batch_size, 1, 1});
    auto scaled_R = R * scale.view({batch_size, 1, 1});
    trans.index_put_({Slice(), Slice(0, 3), Slice(0, 3)}, scaled_R);
    trans.index_put_({Slice(), Slice(0, 3), 3}, t.squeeze(-1));
    return trans;
}

torch::Tensor rigid_transform_3d_batch_torch(
    const torch::Tensor& A,
    const torch::Tensor& B,
    bool with_scaling,
    const c10::optional<torch::Tensor>& weights_opt = c10::nullopt) {
    auto weights = weights_opt.has_value()
        ? weights_opt.value().clone()
        : torch::ones({A.size(0), A.size(1)}, A.options().dtype(torch::kFloat32));
    auto weight_sum = weights.sum(1, true) + 1e-6f;
    weights = weights / weight_sum;

    auto centroid_A = (A * weights.unsqueeze(-1)).sum(1, true);
    auto centroid_B = (B * weights.unsqueeze(-1)).sum(1, true);
    auto Am = A - centroid_A;
    auto Bm = B - centroid_B;
    auto H = Am.transpose(1, 2).bmm(Bm * weights.unsqueeze(-1));

    auto svd = torch::svd(H);
    auto U = std::get<0>(svd);
    auto S = std::get<1>(svd);
    auto V = std::get<2>(svd);

    auto delta = torch::det(V.bmm(U.transpose(1, 2)));
    auto diag = torch::eye(3, A.options()).unsqueeze(0).repeat({A.size(0), 1, 1});
    diag.index_put_({Slice(), 2, 2}, delta);
    auto R = V.bmm(diag).bmm(U.transpose(1, 2));

    torch::Tensor scale;
    if (with_scaling) {
        auto var_A = (Am.pow(2).sum(-1) * weights).sum(1);
        auto sd = S.index({Slice(), 0}) + S.index({Slice(), 1}) + S.index({Slice(), 2}) * delta;
        scale = sd / (var_A + 1e-6f);
    } else {
        scale = torch::ones({A.size(0)}, A.options().dtype(torch::kFloat32));
    }

    auto t = centroid_B.transpose(1, 2) - scale.view({A.size(0), 1, 1}) * R.bmm(centroid_A.transpose(1, 2));
    return integrate_transform(R, t, scale);
}

std::pair<torch::Tensor, torch::Tensor> score_transform_batch_torch(
    const torch::Tensor& transforms,
    const torch::Tensor& src,
    const torch::Tensor& dst,
    Scalar tau_inlier,
    Metric metric) {
    auto R = transforms.index({Slice(), Slice(0, 3), Slice(0, 3)});
    auto t = transforms.index({Slice(), Slice(0, 3), 3}).unsqueeze(1);
    auto pred = torch::matmul(src.unsqueeze(0), R.transpose(1, 2)) + t;
    auto residuals = torch::norm(pred - dst.unsqueeze(0), 2, -1);
    auto inlier_mask = residuals < tau_inlier;
    auto inlier_counts = inlier_mask.sum(1).to(torch::kFloat32);

    torch::Tensor scores;
    if (metric == Metric::IN) {
        scores = inlier_counts.clone();
    } else if (metric == Metric::MAE) {
        auto values = torch::clamp((tau_inlier - residuals) / std::max(tau_inlier, kEps), 0.0f, 1.0f);
        scores = (values * inlier_mask.to(torch::kFloat32)).sum(1);
    } else {
        auto values = torch::clamp(tau_inlier - residuals, 0.0f);
        values = values.pow(2) / std::max(tau_inlier * tau_inlier, kEps);
        scores = (values * inlier_mask.to(torch::kFloat32)).sum(1);
    }
    return {scores, inlier_counts};
}

// Tensor-native pipeline helpers (zero-copy path)

torch::Tensor power_iteration_tensor(const torch::Tensor& M, int num_iter = 10, float eps = 1e-6f) {
    auto M_d = M.to(torch::kFloat64);
    auto v = torch::ones({M.size(0)}, M_d.options());
    for (int it = 0; it < num_iter; ++it) {
        auto v_new = torch::mv(M_d, v);
        auto norm_val = v_new.norm();
        if (norm_val.item<double>() < eps) break;
        v_new = v_new / (norm_val + eps);
        if ((v - v_new).norm().item<double>() < eps) { v = v_new; break; }
        v = v_new;
    }
    v = v.clamp_min(0.0);
    v = v / (v.sum() + eps);
    return v.to(torch::kFloat32);
}

struct MultiscaleResultT {
    torch::Tensor fused;
    torch::Tensor scale_weights;
};

MultiscaleResultT compute_multiscale_compat_tensor(
    const torch::Tensor& src_t,
    const torch::Tensor& dst_t,
    const std::vector<Scalar>& tau_list,
    Scalar radiu_nms,
    FusionMode fusion)
{
    auto src_dist = torch::norm(src_t.unsqueeze(1) - src_t.unsqueeze(0), 2, -1);
    auto dst_dist = torch::norm(dst_t.unsqueeze(1) - dst_t.unsqueeze(0), 2, -1);
    auto cross_dist = torch::abs(src_dist - dst_dist);
    auto mask = build_mask(src_dist, dst_dist, radiu_nms);

    const int64_t n = src_t.size(0);
    std::vector<torch::Tensor> levels;
    std::vector<float> densities;
    levels.reserve(tau_list.size());
    densities.reserve(tau_list.size());

    for (Scalar tau : tau_list) {
        auto compat = compute_compatibility_from_cross_dist(cross_dist, mask, tau, false, true);
        auto sc2 = torch::matmul(compat, compat) * compat;
        densities.push_back(compat.sum().item<float>() / std::max<float>(static_cast<float>(n * n - n), kEps));
        levels.push_back(sc2);
    }

    auto device = src_t.device();
    auto inlier_ratios = torch::tensor(densities, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto quality = torch::exp(-torch::pow(inlier_ratios - 0.2f, 2) / 0.08f);
    auto sw = quality / (quality.sum() + kEps);

    torch::Tensor fused;
    if (fusion == FusionMode::Sum) {
        fused = torch::zeros_like(levels[0]);
        for (const auto& l : levels) fused = fused + l;
        fused = fused / static_cast<float>(levels.size());
    } else if (fusion == FusionMode::Max) {
        fused = levels[0].clone();
        for (size_t i = 1; i < levels.size(); ++i)
            fused = torch::maximum(fused, levels[i]);
    } else {
        fused = torch::zeros_like(levels[0]);
        for (size_t i = 0; i < levels.size(); ++i)
            fused = fused + sw.index({static_cast<int64_t>(i)}) * levels[i];
    }
    return {fused, sw};
}

torch::Tensor compute_single_compat_tensor(
    const torch::Tensor& src_t,
    const torch::Tensor& dst_t,
    Scalar tau, bool use_sc2, bool hard, Scalar radiu_nms)
{
    auto src_dist = torch::norm(src_t.unsqueeze(1) - src_t.unsqueeze(0), 2, -1);
    auto dst_dist = torch::norm(dst_t.unsqueeze(1) - dst_t.unsqueeze(0), 2, -1);
    auto cross_dist = torch::abs(src_dist - dst_dist);
    auto mask = build_mask(src_dist, dst_dist, radiu_nms);
    return compute_compatibility_from_cross_dist(cross_dist, mask, tau, use_sc2, hard);
}

std::vector<Clique> find_3cliques_from_tensor(
    const torch::Tensor& sc2_t, int num_pivot, int top_k)
{
    const int64_t n = sc2_t.size(0);
    if (n < 3) return {};

    auto sc2_up = torch::triu(sc2_t, 1);
    auto flat = sc2_up.flatten();
    const int np = std::min<int>(num_pivot, static_cast<int>(flat.size(0)));
    if (np <= 0) return {};

    auto top_pivots = torch::topk(flat, np);
    auto pivot_scores = std::get<0>(top_pivots);
    auto pivot_indices = std::get<1>(top_pivots);
    auto pivots = torch::stack({pivot_indices / n, pivot_indices % n}, 1).to(torch::kLong);

    auto row_a = sc2_t.index_select(0, pivots.index({Slice(), 0}));
    auto row_b = sc2_t.index_select(0, pivots.index({Slice(), 1}));
    auto candidate_scores = row_a + row_b + pivot_scores.unsqueeze(1);
    auto valid = (row_a > 0) & (row_b > 0);
    candidate_scores = candidate_scores * valid.to(torch::kFloat32);

    auto device = sc2_t.device();
    auto pivot_rows = torch::arange(np, torch::TensorOptions().dtype(torch::kLong).device(device));
    candidate_scores.index_put_({pivot_rows, pivots.index({Slice(), 0})}, 0);
    candidate_scores.index_put_({pivot_rows, pivots.index({Slice(), 1})}, 0);

    const int actual_top_k = std::min<int>(top_k, static_cast<int>(n));
    auto topk_rows = torch::topk(candidate_scores, actual_top_k, 1);
    auto third_scores = std::get<0>(topk_rows).to(torch::kCPU);
    auto third_indices = std::get<1>(topk_rows).to(torch::kCPU);
    auto pivots_cpu = pivots.to(torch::kCPU);

    std::vector<Clique> cliques;
    cliques.reserve(static_cast<size_t>(np * actual_top_k));
    auto p_acc = pivots_cpu.accessor<int64_t, 2>();
    auto i_acc = third_indices.accessor<int64_t, 2>();
    auto s_acc = third_scores.accessor<float, 2>();
    for (int r = 0; r < np; ++r) {
        for (int c = 0; c < actual_top_k; ++c) {
            if (s_acc[r][c] <= 0.0f) continue;
            cliques.push_back({
                static_cast<int>(p_acc[r][0]),
                static_cast<int>(p_acc[r][1]),
                static_cast<int>(i_acc[r][c])
            });
        }
    }
    return cliques;
}

struct HypothesisResultT {
    torch::Tensor all_T;          // [M, 4, 4]
    torch::Tensor scores;         // [M]
    torch::Tensor inlier_counts;  // [M]
};

HypothesisResultT evaluate_cliques_tensor(
    const std::vector<Clique>& cliques,
    const torch::Tensor& src_t,
    const torch::Tensor& dst_t,
    Scalar tau_inlier, bool with_scaling, Metric metric)
{
    HypothesisResultT result;
    if (cliques.empty()) {
        result.all_T = torch::empty({0, 4, 4}, src_t.options());
        result.scores = torch::empty({0}, src_t.options());
        result.inlier_counts = torch::empty({0}, src_t.options());
        return result;
    }

    const int cs = static_cast<int>(cliques[0].size());
    auto clique_cpu = torch::empty({static_cast<int64_t>(cliques.size()), cs}, torch::kLong);
    auto c_acc = clique_cpu.accessor<int64_t, 2>();
    for (size_t i = 0; i < cliques.size(); ++i)
        for (int j = 0; j < cs; ++j)
            c_acc[i][j] = cliques[i][j];

    auto device = src_t.device();
    auto clique_dev = clique_cpu.to(device);
    auto src_sub = src_t.index_select(0, clique_dev.reshape({-1}))
                        .view({static_cast<long>(cliques.size()), cs, 3});
    auto dst_sub = dst_t.index_select(0, clique_dev.reshape({-1}))
                        .view({static_cast<long>(cliques.size()), cs, 3});
    auto transforms = rigid_transform_3d_batch_torch(src_sub, dst_sub, with_scaling);
    auto [scores, counts] = score_transform_batch_torch(transforms, src_t, dst_t, tau_inlier, metric);
    result.all_T = transforms;
    result.scores = scores;
    result.inlier_counts = counts;
    return result;
}

std::pair<torch::Tensor, torch::Tensor> confidence_scoring_tensor(
    const torch::Tensor& transforms,
    const torch::Tensor& src_t,
    const torch::Tensor& dst_t,
    const torch::Tensor& sc2_weights,
    Scalar tau_inlier, Scalar alpha)
{
    auto R = transforms.index({Slice(), Slice(0, 3), Slice(0, 3)});
    auto t = transforms.index({Slice(), Slice(0, 3), 3}).unsqueeze(1);
    auto pred = torch::matmul(src_t.unsqueeze(0), R.transpose(1, 2)) + t;
    auto residuals = torch::norm(pred - dst_t.unsqueeze(0), 2, -1);
    auto inlier_mask = residuals < tau_inlier;
    auto inlier_counts = inlier_mask.sum(1).to(torch::kFloat32);
    auto weighted_sum = (inlier_mask.to(torch::kFloat32) * sc2_weights.unsqueeze(0)).sum(1);
    auto n_f = static_cast<float>(src_t.size(0));
    auto norm_count = inlier_counts / std::max(n_f, kEps);
    auto norm_weighted = weighted_sum / (sc2_weights.sum() + kEps);
    auto scores = alpha * norm_count + (1.0f - alpha) * norm_weighted;
    return {scores, inlier_counts};
}

std::vector<Clique> extend_cliques_tensor(
    const torch::Tensor& sc2_t,
    const std::vector<Clique>& cliques,
    int target_size)
{
    if (cliques.empty()) return {};
    const int cs = static_cast<int>(cliques[0].size());
    if (target_size <= cs) return cliques;

    const int64_t n = sc2_t.size(0);
    int max_cl = std::min(static_cast<int>(cliques.size()), 500);
    auto device = sc2_t.device();

    auto idx_cpu = torch::empty({max_cl, cs}, torch::kLong);
    auto idx_acc = idx_cpu.accessor<int64_t, 2>();
    for (int i = 0; i < max_cl; ++i)
        for (int j = 0; j < cs; ++j)
            idx_acc[i][j] = cliques[i][j];
    auto idx_t = idx_cpu.to(device);

    // Gather SC2 rows for all clique members: [max_cl, cs, N]
    auto rows = sc2_t.index_select(0, idx_t.reshape({-1})).view({max_cl, cs, n});
    auto all_pos = (rows > 0).all(1);   // [max_cl, N]
    auto scores = rows.sum(1);           // [max_cl, N]
    scores.masked_fill_(~all_pos, 0.0f);

    // Mask out existing clique members
    for (int j = 0; j < cs; ++j) {
        scores.scatter_(1, idx_t.slice(1, j, j + 1), 0.0);
    }

    auto best = scores.max(1);
    auto bs_cpu = std::get<0>(best).to(torch::kCPU);
    auto bi_cpu = std::get<1>(best).to(torch::kCPU);
    auto bs_acc_r = bs_cpu.accessor<float, 1>();
    auto bi_acc_r = bi_cpu.accessor<int64_t, 1>();

    std::vector<Clique> extended;
    extended.reserve(max_cl);
    for (int i = 0; i < max_cl; ++i) {
        if (bs_acc_r[i] <= 0.0f) continue;
        Clique ext = cliques[i];
        ext.push_back(static_cast<int>(bi_acc_r[i]));
        extended.push_back(std::move(ext));
    }

    if (!extended.empty() && static_cast<int>(extended[0].size()) < target_size) {
        return extend_cliques_tensor(sc2_t, extended, target_size);
    }
    return extended;
}

}  // namespace

bool gpu_backend_available() {
    return torch::cuda::is_available();
}

MatrixX compute_spatial_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau,
    bool use_sc2,
    bool hard,
    Scalar radiu_nms,
    int gpu_device) {
    auto device = make_device(gpu_device);
    auto src_t = matrixx_to_tensor(src, device);
    auto dst_t = matrixx_to_tensor(dst, device);
    auto src_dist = torch::norm(src_t.unsqueeze(1) - src_t.unsqueeze(0), 2, -1);
    auto dst_dist = torch::norm(dst_t.unsqueeze(1) - dst_t.unsqueeze(0), 2, -1);
    auto cross_dist = torch::abs(src_dist - dst_dist);
    auto mask = build_mask(src_dist, dst_dist, radiu_nms);
    return tensor_to_matrixx(compute_compatibility_from_cross_dist(cross_dist, mask, tau, use_sc2, hard));
}

std::pair<MatrixX, VectorX> compute_multiscale_compatibility_gpu(
    const MatrixX& src,
    const MatrixX& dst,
    const std::vector<Scalar>& tau_list,
    Scalar radiu_nms,
    FusionMode fusion,
    int gpu_device) {
    auto device = make_device(gpu_device);
    auto src_t = matrixx_to_tensor(src, device);
    auto dst_t = matrixx_to_tensor(dst, device);
    auto src_dist = torch::norm(src_t.unsqueeze(1) - src_t.unsqueeze(0), 2, -1);
    auto dst_dist = torch::norm(dst_t.unsqueeze(1) - dst_t.unsqueeze(0), 2, -1);
    auto cross_dist = torch::abs(src_dist - dst_dist);
    auto mask = build_mask(src_dist, dst_dist, radiu_nms);

    std::vector<torch::Tensor> levels;
    std::vector<float> densities;
    levels.reserve(tau_list.size());
    densities.reserve(tau_list.size());

    const auto n = src.rows();
    for (Scalar tau : tau_list) {
        auto compatibility = compute_compatibility_from_cross_dist(cross_dist, mask, tau, false, true);
        auto sc2 = torch::matmul(compatibility, compatibility) * compatibility;
        densities.push_back(static_cast<float>(compatibility.sum().item<float>() / std::max<Scalar>(static_cast<Scalar>(n * n - n), kEps)));
        levels.push_back(sc2);
    }

    auto inlier_ratios = torch::tensor(densities, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto quality = torch::exp(-torch::pow(inlier_ratios - 0.2f, 2) / 0.08f);
    auto scale_weights = quality / (quality.sum() + kEps);

    torch::Tensor fused;
    if (fusion == FusionMode::Sum) {
        fused = torch::zeros_like(levels[0]);
        for (const auto& level : levels) {
            fused = fused + level;
        }
        fused = fused / static_cast<float>(levels.size());
    } else if (fusion == FusionMode::Max) {
        fused = levels[0].clone();
        for (size_t index = 1; index < levels.size(); ++index) {
            fused = torch::maximum(fused, levels[index]);
        }
    } else {
        fused = torch::zeros_like(levels[0]);
        for (size_t index = 0; index < levels.size(); ++index) {
            fused = fused + scale_weights.index({static_cast<long>(index)}) * levels[index];
        }
    }

    return {tensor_to_matrixx(fused), tensor_to_vectorx(scale_weights)};
}

std::vector<Clique> find_3cliques_fast_gpu(
    const MatrixX& SC2,
    int num_pivot,
    int top_k,
    int gpu_device) {
    const Index n = SC2.rows();
    if (n < 3) {
        return {};
    }

    auto device = make_device(gpu_device);
    auto sc2_t = matrixx_to_tensor(SC2, device);
    auto sc2_up = torch::triu(sc2_t, 1);
    auto flat = sc2_up.flatten();
    const int np = std::min<int>(num_pivot, static_cast<int>(flat.size(0)));
    if (np <= 0) {
        return {};
    }

    auto top_pivots = torch::topk(flat, np);
    auto pivot_scores = std::get<0>(top_pivots);
    auto pivot_indices = std::get<1>(top_pivots);
    auto pivots = torch::stack({pivot_indices / n, pivot_indices % n}, 1).to(torch::kLong);

    auto row_a = sc2_t.index_select(0, pivots.index({Slice(), 0}));
    auto row_b = sc2_t.index_select(0, pivots.index({Slice(), 1}));
    auto candidate_scores = row_a + row_b + pivot_scores.unsqueeze(1);
    auto valid = (row_a > 0) & (row_b > 0);
    candidate_scores = candidate_scores * valid.to(torch::kFloat32);
    auto pivot_rows = torch::arange(np, torch::TensorOptions().dtype(torch::kLong).device(device));
    candidate_scores.index_put_({pivot_rows, pivots.index({Slice(), 0})}, 0);
    candidate_scores.index_put_({pivot_rows, pivots.index({Slice(), 1})}, 0);

    const int actual_top_k = std::min<int>(top_k, static_cast<int>(n));
    auto topk_rows = torch::topk(candidate_scores, actual_top_k, 1);
    auto third_scores = std::get<0>(topk_rows).to(torch::kCPU);
    auto third_indices = std::get<1>(topk_rows).to(torch::kCPU);
    auto pivots_cpu = pivots.to(torch::kCPU);

    std::vector<Clique> cliques;
    cliques.reserve(static_cast<size_t>(np * actual_top_k));
    auto p_acc = pivots_cpu.accessor<int64_t, 2>();
    auto i_acc = third_indices.accessor<int64_t, 2>();
    auto s_acc = third_scores.accessor<float, 2>();
    for (int row = 0; row < np; ++row) {
        for (int col = 0; col < actual_top_k; ++col) {
            if (s_acc[row][col] <= 0.0f) {
                continue;
            }
            cliques.push_back({
                static_cast<int>(p_acc[row][0]),
                static_cast<int>(p_acc[row][1]),
                static_cast<int>(i_acc[row][col])
            });
        }
    }
    return cliques;
}

HypothesisResult evaluate_clique_hypotheses_batch_gpu(
    const std::vector<Clique>& cliques,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    bool with_scaling,
    Metric metric,
    int gpu_device) {
    if (cliques.empty()) {
        return evaluate_clique_hypotheses_batch(cliques, src, dst, tau_inlier, with_scaling, metric);
    }

    auto device = make_device(gpu_device);
    const int clique_size = static_cast<int>(cliques.front().size());
    auto clique_tensor = torch::empty({static_cast<int64_t>(cliques.size()), clique_size}, torch::TensorOptions().dtype(torch::kLong));
    auto c_acc = clique_tensor.accessor<int64_t, 2>();
    for (size_t row = 0; row < cliques.size(); ++row) {
        for (int col = 0; col < clique_size; ++col) {
            c_acc[row][col] = cliques[row][col];
        }
    }

    auto src_t = matrixx_to_tensor(src, device);
    auto dst_t = matrixx_to_tensor(dst, device);
    auto clique_device = clique_tensor.to(device);
    auto src_sub = src_t.index_select(0, clique_device.reshape({-1})).view({static_cast<long>(cliques.size()), clique_size, 3});
    auto dst_sub = dst_t.index_select(0, clique_device.reshape({-1})).view({static_cast<long>(cliques.size()), clique_size, 3});
    auto transforms = rigid_transform_3d_batch_torch(src_sub, dst_sub, with_scaling);
    auto scores_and_counts = score_transform_batch_torch(transforms, src_t, dst_t, tau_inlier, metric);

    HypothesisResult result;
    result.all_T = tensor_to_matrix4_list(transforms);
    result.scores = tensor_to_vectorx(scores_and_counts.first);
    result.inlier_counts = tensor_to_vectorx(scores_and_counts.second);

    Index best_index = 0;
    result.scores.maxCoeff(&best_index);
    result.best_T = result.all_T[best_index];
    result.best_inliers = static_cast<int>(result.inlier_counts(best_index));
    return result;
}

std::pair<VectorX, VectorX> score_transform_batch_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    Scalar tau_inlier,
    Metric metric,
    int gpu_device) {
    if (T_list.empty()) {
        return {VectorX(), VectorX()};
    }
    auto device = make_device(gpu_device);
    auto transforms = matrix4_list_to_tensor(T_list, device);
    auto src_t = matrixx_to_tensor(src, device);
    auto dst_t = matrixx_to_tensor(dst, device);
    auto scores_and_counts = score_transform_batch_torch(transforms, src_t, dst_t, tau_inlier, metric);
    return {tensor_to_vectorx(scores_and_counts.first), tensor_to_vectorx(scores_and_counts.second)};
}

std::pair<VectorX, VectorX> confidence_weighted_scoring_gpu(
    const std::vector<Matrix4>& T_list,
    const MatrixX& src,
    const MatrixX& dst,
    const VectorX& SC2_weights,
    Scalar tau_inlier,
    Scalar alpha,
    int gpu_device) {
    if (T_list.empty()) {
        return {VectorX(), VectorX()};
    }

    auto device = make_device(gpu_device);
    auto transforms = matrix4_list_to_tensor(T_list, device);
    auto src_t = matrixx_to_tensor(src, device);
    auto dst_t = matrixx_to_tensor(dst, device);
    auto weight_t = vectorx_to_tensor(SC2_weights, device);

    auto R = transforms.index({Slice(), Slice(0, 3), Slice(0, 3)});
    auto t = transforms.index({Slice(), Slice(0, 3), 3}).unsqueeze(1);
    auto pred = torch::matmul(src_t.unsqueeze(0), R.transpose(1, 2)) + t;
    auto residuals = torch::norm(pred - dst_t.unsqueeze(0), 2, -1);
    auto inlier_mask = residuals < tau_inlier;
    auto inlier_counts = inlier_mask.sum(1).to(torch::kFloat32);
    auto weighted_sum = (inlier_mask.to(torch::kFloat32) * weight_t.unsqueeze(0)).sum(1);
    auto norm_count = inlier_counts / std::max<Scalar>(static_cast<Scalar>(src.rows()), kEps);
    auto norm_weighted = weighted_sum / (weight_t.sum() + kEps);
    auto scores = alpha * norm_count + (1.0f - alpha) * norm_weighted;
    return {tensor_to_vectorx(scores), tensor_to_vectorx(inlier_counts)};
}

// Zero-copy tensor-based registration
TransformResult enhanced_registration_tensor(
    torch::Tensor src_in,
    torch::Tensor dst_in,
    const RegistrationConfig& cfg)
{
    auto device = make_device(cfg.gpu_device);
    auto src_t = src_in.to(device, torch::kFloat32, /*non_blocking=*/false, /*copy=*/false).contiguous();
    auto dst_t = dst_in.to(device, torch::kFloat32, false, false).contiguous();

    const int64_t n = src_t.size(0);
    Stats stats;
    const bool advanced_mode = cfg.use_advanced && (!cfg.classic_mode);
    stats.set("method", std::string(advanced_mode ? "tensor_advanced_gpu" : "tensor_base_gpu"));
    stats.set("gpu_backend", 1);
    stats.set("n_input", static_cast<int>(n));

    // Explicitly align advanced/base semantics in tensor path to avoid relying
    // only on cfg.use_advanced when runtime behavior differs.
    const bool use_multiscale_rt = advanced_mode ? cfg.use_multiscale : false;
    const bool use_4clique_rt = advanced_mode ? cfg.use_4clique : false;
    const bool use_confidence_scoring_rt = advanced_mode ? cfg.use_confidence_scoring : false;

    bool with_scaling = cfg.with_scaling;

    // Step 1: Spatial compatibility (stays on GPU)
    torch::Tensor SC2_t;
    if (use_multiscale_rt) {
        std::vector<Scalar> tau_list = {
            cfg.tau_compat * 0.7f, cfg.tau_compat,
            cfg.tau_compat * 1.5f, cfg.tau_compat * 2.5f};
        auto ms = compute_multiscale_compat_tensor(src_t, dst_t, tau_list, cfg.radiu_nms, FusionMode::Adaptive);
        SC2_t = ms.fused;
        stats.set("multiscale", 1);
    } else {
        SC2_t = compute_single_compat_tensor(src_t, dst_t, cfg.tau_compat, true, cfg.hard, cfg.radiu_nms);
        stats.set("multiscale", 0);
    }

    // SC2 weights (on GPU)
    auto sc2_row_sum = SC2_t.sum(1);
    auto sc2_weights_t = sc2_row_sum / (sc2_row_sum.sum() + kEps);

    // Power iteration (on GPU)
    auto weights_pi_t = power_iteration_tensor(SC2_t);

    // Step 2: 3-clique search (on GPU tensor)
    auto cliques_3 = find_3cliques_from_tensor(SC2_t, cfg.num_pivot, 2);
    stats.set("n_cliques_3", static_cast<int>(cliques_3.size()));

    // 4-clique extension (on GPU tensor)
    std::vector<Clique> cliques_4;
    if (use_4clique_rt && !cliques_3.empty()) {
        cliques_4 = extend_cliques_tensor(SC2_t, cliques_3, 4);
    }

    // Step 3: Collect candidate transforms (all on GPU)
    std::vector<torch::Tensor> candidate_T_tensors;

    // 3-clique hypotheses
    if (!cliques_3.empty()) {
        auto hr = evaluate_cliques_tensor(cliques_3, src_t, dst_t, cfg.tau_inlier, with_scaling, cfg.metric);

        torch::Tensor scores, ic;
        if (use_confidence_scoring_rt) {
            std::tie(scores, ic) = confidence_scoring_tensor(
                hr.all_T, src_t, dst_t, sc2_weights_t, cfg.tau_inlier, cfg.confidence_alpha);
        } else {
            std::tie(scores, ic) = score_transform_batch_torch(
                hr.all_T, src_t, dst_t, cfg.tau_inlier, cfg.metric);
        }

        int k = cfg.use_multi_hypo
            ? std::min(cfg.num_hypo, static_cast<int>(hr.all_T.size(0)))
            : 1;
        if (k > 0 && scores.size(0) > 0) {
            auto topk = torch::topk(scores, std::min(k, static_cast<int>(scores.size(0))));
            auto topk_idx = std::get<1>(topk);
            auto topk_cpu = topk_idx.to(torch::kCPU);
            auto topk_acc = topk_cpu.accessor<int64_t, 1>();
            for (int i = 0; i < static_cast<int>(topk_cpu.size(0)); ++i)
                candidate_T_tensors.push_back(hr.all_T[topk_acc[i]]);
        }
    }

    // 4-clique hypotheses
    if (use_4clique_rt && !cliques_4.empty()) {
        auto hr4 = evaluate_cliques_tensor(cliques_4, src_t, dst_t, cfg.tau_inlier, with_scaling, cfg.metric);

        torch::Tensor scores, ic;
        if (use_confidence_scoring_rt) {
            std::tie(scores, ic) = confidence_scoring_tensor(
                hr4.all_T, src_t, dst_t, sc2_weights_t, cfg.tau_inlier, cfg.confidence_alpha);
        } else {
            std::tie(scores, ic) = score_transform_batch_torch(
                hr4.all_T, src_t, dst_t, cfg.tau_inlier, cfg.metric);
        }

        int k = cfg.use_multi_hypo
            ? std::min(std::max(1, cfg.num_hypo / 2), static_cast<int>(hr4.all_T.size(0)))
            : 1;
        if (k > 0 && scores.size(0) > 0) {
            auto topk = torch::topk(scores, std::min(k, static_cast<int>(scores.size(0))));
            auto topk_idx = std::get<1>(topk);
            auto topk_cpu = topk_idx.to(torch::kCPU);
            auto topk_acc = topk_cpu.accessor<int64_t, 1>();
            for (int i = 0; i < static_cast<int>(topk_cpu.size(0)); ++i)
                candidate_T_tensors.push_back(hr4.all_T[topk_acc[i]]);
        }
    }

    // LGR (on GPU)
    if (cfg.use_lgr && n >= 6) {
        Scalar kp = std::clamp(cfg.lgr_keep_ratio, 0.05f, 1.0f);
        int k_keep = std::max(6, static_cast<int>(std::round(n * kp)));
        k_keep = std::min(k_keep, static_cast<int>(n));

        auto topk_w = torch::topk(weights_pi_t, k_keep);
        auto topk_idx = std::get<1>(topk_w);
        auto src_lgr = src_t.index_select(0, topk_idx);
        auto dst_lgr = dst_t.index_select(0, topk_idx);
        auto T_lgr = rigid_transform_3d_batch_torch(
            src_lgr.unsqueeze(0), dst_lgr.unsqueeze(0), with_scaling);
        candidate_T_tensors.push_back(T_lgr.squeeze(0));
    }

    // Fallback
    if (candidate_T_tensors.empty()) {
        auto T_fb = rigid_transform_3d_batch_torch(
            src_t.unsqueeze(0), dst_t.unsqueeze(0), with_scaling,
            weights_pi_t.unsqueeze(0));
        candidate_T_tensors.push_back(T_fb.squeeze(0));
    }
    stats.set("n_candidates", static_cast<int>(candidate_T_tensors.size()));

    // Step 4: Refinement (download to Eigen once)
    MatrixX src_eigen = tensor_to_matrixx(src_t);
    MatrixX dst_eigen = tensor_to_matrixx(dst_t);

    std::vector<Matrix4> refined_T;
    std::vector<Stats> refined_stats;
    refined_T.reserve(candidate_T_tensors.size());
    refined_stats.reserve(candidate_T_tensors.size());

    for (auto& T_tensor : candidate_T_tensors) {
        auto T_cpu = T_tensor.to(torch::kCPU).contiguous();
        Matrix4 T0;
        auto tacc = T_cpu.accessor<float, 2>();
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                T0(r, c) = tacc[r][c];

        Matrix4 T_ref;
        Stats rs;
        if (cfg.refine_mode == RefineMode::Classic) {
            std::tie(T_ref, rs) = post_refinement(
                T0, src_eigen, dst_eigen, cfg.refine_iter, cfg.tau_inlier, true, with_scaling, true);
        } else if (cfg.refine_mode == RefineMode::Progressive) {
            std::tie(T_ref, rs) = progressive_refinement(
                T0, src_eigen, dst_eigen, cfg.refine_iter,
                cfg.tau_inlier * 2.0f, cfg.tau_inlier * 0.8f,
                WeightSchedule::Annealing, with_scaling);
        } else {
            std::tie(T_ref, rs) = gnc_robust_refinement(
                T0, src_eigen, dst_eigen, cfg.tau_inlier, cfg.refine_iter, 1.0f, 0.01f, with_scaling);
        }
        refined_T.push_back(T_ref);
        refined_stats.push_back(rs);
    }

    // Step 5: Final scoring (back on GPU)
    auto refined_T_tensor = matrix4_list_to_tensor(refined_T, device);
    torch::Tensor final_scores, final_inlier_counts;
    if (use_confidence_scoring_rt) {
        std::tie(final_scores, final_inlier_counts) = confidence_scoring_tensor(
            refined_T_tensor, src_t, dst_t, sc2_weights_t, cfg.tau_inlier, cfg.confidence_alpha);
    } else {
        std::tie(final_scores, final_inlier_counts) = score_transform_batch_torch(
            refined_T_tensor, src_t, dst_t, cfg.tau_inlier, cfg.metric);
    }

    int best_idx = torch::argmax(final_scores).item<int>();
    Matrix4 best_T = refined_T[best_idx];

    stats.set("selected_idx", best_idx);
    const int best_inliers = static_cast<int>(final_inlier_counts[best_idx].item<float>());
    const float best_score = final_scores[best_idx].item<float>();
    stats.set("selected_inliers", best_inliers);
    stats.set("num_inliers", best_inliers);
    stats.set("best_score", static_cast<double>(best_score));
    stats.set("inlier_ratio", static_cast<double>(best_inliers) / std::max<double>(static_cast<double>(n), 1.0));

    auto& bs = refined_stats[best_idx];
    for (auto& [k, v] : bs.fvals) stats.fvals[k] = v;
    for (auto& [k, v] : bs.ivals) stats.ivals[k] = v;
    for (auto& [k, v] : bs.svals) stats.svals[k] = v;

    TransformResult tr;
    tr.T = best_T;
    Matrix3 sR = best_T.block<3, 3>(0, 0);
    tr.t = best_T.block<3, 1>(0, 3);
    tr.s = with_scaling ? sR.col(0).norm() : 1.0f;
    tr.R = sR / std::max(tr.s, kEps);
    tr.stats = stats;
    return tr;
}

}  // namespace gram
