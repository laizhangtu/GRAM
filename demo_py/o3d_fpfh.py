"""Run GRAM on one Open3D FPFH point-cloud registration example."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pygram


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "demo_data"
CUDA_WARMED_UP = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract or load FPFH correspondences and register them with GRAM."
    )
    parser.add_argument(
        "--index",
        help="Only run this demo pair repeatedly; by default all pairs are processed.",
    )
    parser.add_argument("--voxel-size", type=float, default=1.0)
    parser.add_argument("--tau-compat", type=float, default=0.1)
    parser.add_argument("--tau-inlier", type=float, default=0.4)
    parser.add_argument("--num-pivot", type=int, default=2500)
    parser.add_argument("--max-correspondences", type=int, default=1000)
    parser.add_argument(
        "--recompute-fpfh",
        action="store_true",
        help="Ignore cached correspondences and recompute them with Open3D.",
    )
    parser.add_argument("--cpu", action="store_true", help="Disable the CUDA tensor path.")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the CUDA warm-up call before timing registration.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open an Open3D window showing the registration result.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process the selected pair or all available pairs once, then exit.",
    )
    return parser.parse_args()


def available_indices() -> list[str]:
    indices = sorted(path.name.removesuffix("_pts_src.ply") for path in DATA_DIR.glob("*_pts_src.ply"))
    if not indices:
        raise FileNotFoundError(f"No demo point-cloud pairs found in {DATA_DIR}.")
    return indices


def load_point_clouds(index: str) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, np.ndarray]:
    src_path = DATA_DIR / f"{index}_pts_src.ply"
    dst_path = DATA_DIR / f"{index}_pts_dst.ply"
    transform_path = DATA_DIR / f"{index}_trans.txt"
    missing = [path for path in (src_path, dst_path, transform_path) if not path.is_file()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing demo data: {names}")

    src = o3d.io.read_point_cloud(str(src_path))
    dst = o3d.io.read_point_cloud(str(dst_path))
    transform_gt = np.loadtxt(transform_path, dtype=np.float32)
    return src, dst, transform_gt


def compute_fpfh(
    point_cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    downsampled = point_cloud.voxel_down_sample(voxel_size)
    downsampled.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=30)
    )
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        downsampled,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0, max_nn=100),
    )
    return downsampled, feature


def compute_correspondences(
    src: o3d.geometry.PointCloud,
    dst: o3d.geometry.PointCloud,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    src_down, src_fpfh = compute_fpfh(src, voxel_size)
    dst_down, dst_fpfh = compute_fpfh(dst, voxel_size)
    correspondence_indices = np.asarray(
        o3d.pipelines.registration.correspondences_from_features(
            src_fpfh,
            dst_fpfh,
            mutual_filter=False,
        )
    )
    if correspondence_indices.size == 0:
        raise RuntimeError("Open3D did not find any FPFH correspondences.")

    src_points = np.asarray(src_down.points)[correspondence_indices[:, 0]]
    dst_points = np.asarray(dst_down.points)[correspondence_indices[:, 1]]
    return src_points.astype(np.float32), dst_points.astype(np.float32)


def load_or_compute_correspondences(
    index: str,
    src: o3d.geometry.PointCloud,
    dst: o3d.geometry.PointCloud,
    voxel_size: float,
    recompute: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    src_path = DATA_DIR / f"{index}_fpfh_kpts_src.txt"
    dst_path = DATA_DIR / f"{index}_fpfh_kpts_dst.txt"
    if not recompute and src_path.is_file() and dst_path.is_file():
        src_points = np.loadtxt(src_path, dtype=np.float32)
        dst_points = np.loadtxt(dst_path, dtype=np.float32)
        return src_points, dst_points, "cached"

    src_points, dst_points = compute_correspondences(src, dst, voxel_size)
    return src_points, dst_points, "computed"


def limit_correspondences(
    src: np.ndarray,
    dst: np.ndarray,
    max_correspondences: int,
) -> tuple[np.ndarray, np.ndarray]:
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected paired N x 3 arrays, got {src.shape} and {dst.shape}.")
    if src.shape[0] < 3:
        raise ValueError("At least three correspondences are required.")
    if max_correspondences > 0 and src.shape[0] > max_correspondences:
        rng = np.random.default_rng(0)
        indices = rng.choice(src.shape[0], size=max_correspondences, replace=False)
        src = src[indices]
        dst = dst[indices]
    return np.ascontiguousarray(src, dtype=np.float32), np.ascontiguousarray(dst, dtype=np.float32)


def register(
    src: np.ndarray,
    dst: np.ndarray,
    args: argparse.Namespace,
) -> tuple[object, str, float]:
    global CUDA_WARMED_UP

    cfg = pygram.RegistrationConfig()
    cfg.tau_compat = args.tau_compat
    cfg.tau_inlier = args.tau_inlier
    cfg.num_pivot = min(args.num_pivot, src.shape[0])
    cfg.use_multiscale = True
    cfg.use_4clique = True
    cfg.refine_mode = pygram.RefineMode.Progressive

    use_cuda = not args.cpu and pygram.gpu_backend_available()
    if use_cuda:
        import torch

        use_cuda = torch.cuda.is_available() and hasattr(pygram, "enhanced_registration_tensor")
        if use_cuda:
            cfg.use_gpu = True
            src_tensor = torch.from_numpy(src).cuda()
            dst_tensor = torch.from_numpy(dst).cuda()
            if not args.no_warmup and not CUDA_WARMED_UP:
                warmup_size = min(256, src.shape[0])
                num_pivot = cfg.num_pivot
                cfg.num_pivot = min(num_pivot, warmup_size)
                pygram.enhanced_registration_tensor(
                    src_tensor[:warmup_size],
                    dst_tensor[:warmup_size],
                    cfg,
                )
                cfg.num_pivot = num_pivot
                torch.cuda.synchronize()
                CUDA_WARMED_UP = True
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = pygram.enhanced_registration_tensor(src_tensor, dst_tensor, cfg)
            torch.cuda.synchronize()
            return result, "CUDA", time.perf_counter() - start

    cfg.use_gpu = False
    start = time.perf_counter()
    result = pygram.enhanced_registration(src, dst, cfg)
    return result, "CPU", time.perf_counter() - start


def transformation_error(transform_gt: np.ndarray, transform: np.ndarray) -> tuple[float, float]:
    rotation_error = pygram.rotation_error_deg(
        np.asarray(transform[:3, :3], dtype=np.float32),
        np.asarray(transform_gt[:3, :3], dtype=np.float32),
    )
    translation_error = pygram.translation_error(
        np.asarray(transform[:3, 3], dtype=np.float32),
        np.asarray(transform_gt[:3, 3], dtype=np.float32),
    )
    return float(rotation_error), float(translation_error)


def visualize_registration(
    src: o3d.geometry.PointCloud,
    dst: o3d.geometry.PointCloud,
    transform: np.ndarray,
) -> None:
    src_display = copy.deepcopy(src)
    dst_display = copy.deepcopy(dst)
    src_display.transform(transform)
    src_display.paint_uniform_color([1.0, 0.8, 0.0])
    dst_display.paint_uniform_color([0.0, 0.8, 1.0])
    o3d.visualization.draw_geometries(
        [src_display, dst_display],
        window_name="GRAM registration",
    )


def run_pair(args: argparse.Namespace, index: str) -> None:
    src_cloud, dst_cloud, transform_gt = load_point_clouds(index)
    src_points, dst_points, source = load_or_compute_correspondences(
        index,
        src_cloud,
        dst_cloud,
        args.voxel_size,
        args.recompute_fpfh,
    )
    src_points, dst_points = limit_correspondences(
        src_points,
        dst_points,
        args.max_correspondences,
    )

    result, backend, elapsed = register(src_points, dst_points, args)
    transform = np.asarray(result.T)
    rotation_error, translation_error = transformation_error(transform_gt, transform)

    print(f"Pair: {index}")
    print(f"Correspondences: {src_points.shape[0]} ({source})")
    print(f"Backend: {backend}")
    print(f"Registration time: {elapsed * 1000.0:.3f} ms")
    print("Estimated transformation:\n", transform)
    print("Ground-truth transformation:\n", transform_gt)
    print(f"Rotation error: {rotation_error:.4f} deg")
    print(f"Translation error: {translation_error:.4f}")
    print(f"Inlier ratio: {result.stats.getf('inlier_ratio', 0.0):.4f}")

    if args.visualize:
        visualize_registration(src_cloud, dst_cloud, transform)


def main() -> None:
    args = parse_args()
    indices = [args.index] if args.index else available_indices()

    try:
        while True:
            for index in indices:
                run_pair(args, index)
            if args.once:
                break
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
