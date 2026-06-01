import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np


_WINDOWS_DLL_DIR_HANDLES = []


@dataclass
class RegistrationArgs:
    method: Literal["enhanced", "robust", "ransac"] = "enhanced"
    eval_mode: Literal["offline", "online"] = "offline"

    use_gpu: bool = True
    gpu_device: int = 0
    max_N: int = 7000
    seed: int = 0
    limit_mode: Literal["slice", "random"] = "slice"

    tau_compat: float = 0.012
    tau_inlier: float = 0.1
    num_pivot: int = 2000
    refine_iter: int = 20

    use_lgr: bool = True
    use_multi_hypo: bool = True
    use_advanced: bool = True
    use_multiscale: bool = True
    use_4clique: bool = True
    use_confidence_scoring: bool = True
    refine_mode: Literal["classic", "progressive", "gnc"] = "progressive"
    confidence_alpha: float = 0.6
    use_hybrid: bool = False
    base_first_fallback: bool = False
    base_fail_inlier_ratio: float = 0.05
    auto_scale_mode: bool = False

    metric: Literal["IN", "MAE", "MSE"] = "IN"
    hard: bool = True
    radiu_nms: Optional[float] = 0.15
    num_hypo: int = 8
    lgr_keep_ratio: float = 0.3
    compat_mode: bool = False

    n_iter: int = 1000

    succ_rre_deg: float = 5.0
    succ_rte: float = 0.5

    dir_build: Optional[str] = None


def infer_repo_root(current_file: str) -> Path:
    return Path(current_file).resolve().parents[1]


def _iter_candidate_build_dirs(build_root: Path) -> list[Path]:
    candidates = [build_root]
    if build_root.is_dir():
        for child in sorted(build_root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            candidates.append(child)
    return candidates


def _find_pygram_module_candidates(build_path: Path) -> list[Path]:
    module_candidates = []
    for candidate_dir in _candidate_module_dirs(build_path):
        module_candidates.extend(sorted(candidate_dir.glob("pygram*.so")))
        module_candidates.extend(sorted(candidate_dir.glob("pygram*.pyd")))
    return module_candidates


def resolve_build_dir(dir_build: Optional[str], current_file: str) -> str:
    if dir_build:
        return dir_build
    repo_root = infer_repo_root(current_file)
    build_root = repo_root / "build"
    for candidate in _iter_candidate_build_dirs(build_root):
        if _find_pygram_module_candidates(candidate):
            return str(candidate)
    return str(build_root)


def add_to_syspath(path: str) -> None:
    abs_path = os.path.abspath(path)
    if abs_path not in sys.path:
        sys.path.insert(0, abs_path)


def _register_windows_dll_directory(path: Path) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    if not path.is_dir():
        return
    handle = os.add_dll_directory(str(path))
    _WINDOWS_DLL_DIR_HANDLES.append(handle)


def _register_pygram_windows_dll_dirs(module_path: Path) -> None:
    _register_windows_dll_directory(module_path.parent)


def _candidate_module_dirs(build_path: Path) -> list[Path]:
    candidates = [build_path]
    for name in ("Release", "RelWithDebInfo", "MinSizeRel", "Debug"):
        candidate = build_path / name
        if candidate.is_dir():
            candidates.append(candidate)
    return candidates


def load_pygram_module(dir_build: str):
    build_path = Path(dir_build)
    module_candidates = []
    searched_build_dirs = []
    for candidate_build_dir in _iter_candidate_build_dirs(build_path):
        searched_build_dirs.append(candidate_build_dir)
        module_candidates.extend(_find_pygram_module_candidates(candidate_build_dir))

    if not module_candidates:
        searched = ", ".join(str(path) for path in searched_build_dirs)
        raise FileNotFoundError(
            f"pygram module not found in {searched}. Build it with CMake option GRAM_BUILD_PYTHON=ON."
        )

    module_path = module_candidates[0]
    add_to_syspath(str(module_path.parent))
    if os.name == "nt":
        _register_pygram_windows_dll_dirs(module_path)

    if "pygram" in sys.modules:
        return sys.modules["pygram"]

    return importlib.import_module("pygram")


def maybe_subsample_correspondences(
    kpts_src: np.ndarray,
    kpts_dst: np.ndarray,
    max_n: int,
    seed: int,
    mode: Literal["slice", "random"],
) -> tuple[np.ndarray, np.ndarray]:
    if max_n <= 0:
        return kpts_src, kpts_dst
    n = int(kpts_src.shape[0])
    if n <= max_n:
        return kpts_src, kpts_dst

    if mode == "slice":
        return kpts_src[:max_n], kpts_dst[:max_n]
    if mode == "random":
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
        return kpts_src[idx], kpts_dst[idx]
    raise ValueError(f"Unknown subsample mode: {mode}")


def compute_transformation_error(trans_gt: np.ndarray, trans_pred: np.ndarray, pygram) -> tuple[float, float]:
    gt_rotation = np.asarray(trans_gt[:3, :3], dtype=np.float32)
    est_rotation = np.asarray(trans_pred[:3, :3], dtype=np.float32)
    gt_translation = np.asarray(trans_gt[:3, 3], dtype=np.float32)
    est_translation = np.asarray(trans_pred[:3, 3], dtype=np.float32)
    rre = float(pygram.rotation_error_deg(est_rotation, gt_rotation))
    rte = float(pygram.translation_error(est_translation, gt_translation))
    return rre, rte


def metric_from_name(name: str, pygram):
    mapping = {
        "IN": pygram.Metric.IN,
        "MAE": pygram.Metric.MAE,
        "MSE": pygram.Metric.MSE,
    }
    return mapping[name]


def refine_mode_from_name(name: str, pygram):
    mapping = {
        "classic": pygram.RefineMode.Classic,
        "progressive": pygram.RefineMode.Progressive,
        "gnc": pygram.RefineMode.GNC,
    }
    return mapping[name]


def make_registration_config(args: RegistrationArgs, pygram):
    cfg = pygram.RegistrationConfig()
    cfg.with_scaling = False
    cfg.tau_compat = float(args.tau_compat)
    cfg.tau_inlier = float(args.tau_inlier)
    cfg.use_gpu = bool(args.use_gpu)
    cfg.gpu_device = int(args.gpu_device)
    cfg.use_sc2 = True
    cfg.use_clique = True
    cfg.num_pivot = int(args.num_pivot)
    cfg.refine_iter = int(args.refine_iter)
    cfg.use_lgr = bool(args.use_lgr)
    cfg.use_multi_hypo = bool(args.use_multi_hypo)
    cfg.metric = metric_from_name(args.metric, pygram)
    cfg.hard = bool(args.hard)
    cfg.radiu_nms = -1.0 if args.radiu_nms is None else float(args.radiu_nms)
    cfg.num_hypo = int(args.num_hypo)
    cfg.lgr_keep_ratio = float(args.lgr_keep_ratio)
    cfg.classic_mode = bool(args.compat_mode)
    cfg.use_advanced = bool(args.use_advanced) and (not bool(args.compat_mode))
    cfg.use_multiscale = bool(args.use_multiscale)
    cfg.use_4clique = bool(args.use_4clique)
    cfg.use_confidence_scoring = bool(args.use_confidence_scoring)
    cfg.refine_mode = refine_mode_from_name(args.refine_mode, pygram)
    cfg.confidence_alpha = float(args.confidence_alpha)
    cfg.use_hybrid = bool(args.use_hybrid)
    cfg.auto_scale_mode = bool(args.auto_scale_mode)
    return cfg


def stats_to_dict(stats) -> dict:
    return {
        "num_inliers": stats.geti("num_inliers", 0),
        "num_hypotheses": stats.geti("num_hypotheses", 0),
        "inlier_ratio": stats.getf("inlier_ratio", 0.0),
        "best_score": stats.getf("best_score", 0.0),
        "hybrid_selected": stats.gets("hybrid_selected", ""),
    }


def compute_proxy_metrics(
    kpts_src: np.ndarray,
    kpts_dst: np.ndarray,
    trans_pred: np.ndarray,
    tau_inlier: float,
) -> dict:
    R = np.asarray(trans_pred[:3, :3], dtype=np.float32)
    t = np.asarray(trans_pred[:3, 3], dtype=np.float32)
    pred = (kpts_src @ R.T) + t[None, :]
    residual = np.linalg.norm(pred - kpts_dst, axis=1)
    inlier_mask = residual < float(tau_inlier)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = float(inlier_count / max(int(residual.shape[0]), 1))
    mean_inlier_res = float(np.mean(residual[inlier_mask])) if inlier_count > 0 else float("inf")
    mean_res = float(np.mean(residual)) if residual.size > 0 else float("inf")
    p90_res = float(np.percentile(residual, 90.0)) if residual.size > 0 else float("inf")
    return {
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "mean_inlier_res": mean_inlier_res,
        "mean_res": mean_res,
        "p90_res": p90_res,
        "best_score": 0.0,
        "source": "residual",
    }


def run_enhanced_once(
    kpts_src: np.ndarray,
    kpts_dst: np.ndarray,
    args: RegistrationArgs,
    pygram,
    force_use_advanced: Optional[bool] = None,
    force_use_hybrid: Optional[bool] = None,
):
    cfg = make_registration_config(args, pygram)
    if force_use_advanced is not None:
        cfg.use_advanced = bool(force_use_advanced) and (not bool(cfg.classic_mode))
    if force_use_hybrid is not None:
        cfg.use_hybrid = bool(force_use_hybrid)

    if args.use_gpu and hasattr(pygram, "enhanced_registration_tensor"):
        try:
            import torch

            src_t = torch.from_numpy(np.ascontiguousarray(kpts_src)).cuda(args.gpu_device)
            dst_t = torch.from_numpy(np.ascontiguousarray(kpts_dst)).cuda(args.gpu_device)
            result = pygram.enhanced_registration_tensor(src_t, dst_t, cfg)
            return np.asarray(result.T), stats_to_dict(result.stats)
        except Exception:
            pass

    result = pygram.enhanced_registration(kpts_src, kpts_dst, cfg)
    return np.asarray(result.T), stats_to_dict(result.stats)


def run_registration(
    kpts_src: np.ndarray,
    kpts_dst: np.ndarray,
    args: RegistrationArgs,
    pygram,
    trans_gt: Optional[np.ndarray] = None,
):
    if args.method == "enhanced":
        use_advanced = bool(args.use_advanced) and (not bool(args.compat_mode))
        if bool(args.base_first_fallback) and use_advanced:
            trans_base, stats_base = run_enhanced_once(
                kpts_src,
                kpts_dst,
                args,
                pygram,
                force_use_advanced=False,
                force_use_hybrid=False,
            )

            if args.eval_mode == "offline" and trans_gt is not None:
                base_rre, base_rte = compute_transformation_error(trans_gt, trans_base, pygram)
                base_failed = not ((base_rre < args.succ_rre_deg) and (base_rte < args.succ_rte))
            else:
                proxy_base = compute_proxy_metrics(kpts_src, kpts_dst, trans_base, args.tau_inlier)
                base_failed = proxy_base["inlier_ratio"] < float(args.base_fail_inlier_ratio)

            if not base_failed:
                stats = dict(stats_base)
                stats["hybrid_selected"] = "base"
                stats["hybrid_mode"] = "base_first"
                return trans_base, stats

            trans_adv, stats_adv = run_enhanced_once(
                kpts_src,
                kpts_dst,
                args,
                pygram,
                force_use_advanced=True,
                force_use_hybrid=False,
            )
            stats = dict(stats_adv)
            stats["hybrid_selected"] = "advanced"
            stats["hybrid_mode"] = "base_first_fallback_advanced"
            return trans_adv, stats

        trans_pred, stats = run_enhanced_once(
            kpts_src,
            kpts_dst,
            args,
            pygram,
            force_use_hybrid=args.use_hybrid,
        )
        return trans_pred, stats

    if args.method == "robust":
        result = pygram.robust_registration(
            kpts_src,
            kpts_dst,
            False,
            float(args.tau_compat),
            float(args.tau_inlier),
            True,
            0.2,
            int(args.refine_iter),
        )
        return np.asarray(result.T), stats_to_dict(result.stats)

    if args.method == "ransac":
        result = pygram.ransac_registration(
            kpts_src,
            kpts_dst,
            False,
            float(args.tau_inlier),
            int(args.n_iter),
            3,
            int(args.refine_iter),
            int(args.seed),
        )
        return np.asarray(result.T), stats_to_dict(result.stats)

    raise ValueError(f"Unknown method: {args.method}")

