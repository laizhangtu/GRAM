import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from registration_runner import (
	RegistrationArgs,
	add_to_syspath,
	compute_transformation_error,
	load_pygram_module,
	maybe_subsample_correspondences,
	resolve_build_dir,
	run_registration,
)


class WHUTLSDataset:
	def __init__(
		self,
		base_dir: str,
		use_aligned_pc: bool = False,
		max_points_per_cloud: int = 50000,
		voxel_size: float = 0.5,
		normal_radius: float = 1.6,
		feature_radius: float = 4.0,
		normal_max_nn: int = 30,
		feature_max_nn: int = 100,
		seed: int = 0,
	) -> None:
		self.base_dir = base_dir
		self.use_aligned_pc = use_aligned_pc
		self.max_points_per_cloud = int(max_points_per_cloud)
		self.voxel_size = float(voxel_size)
		self.normal_radius = float(normal_radius)
		self.feature_radius = float(feature_radius)
		self.normal_max_nn = int(normal_max_nn)
		self.feature_max_nn = int(feature_max_nn)
		self.seed = int(seed)
		self._pc_cache: dict[str, np.ndarray] = {}

		if not os.path.isdir(self.base_dir):
			raise ValueError(f"Dataset path does not exist: {self.base_dir}")

		self.pairs = self._collect_pairs()
		if not self.pairs:
			raise ValueError(f"No valid WHUTLS pairs found under {self.base_dir}")

	@staticmethod
	def _point_id_aliases(name: str) -> list[str]:
		aliases: list[str] = []
		seen: set[str] = set()

		def add(alias: str) -> None:
			if alias and alias not in seen:
				seen.add(alias)
				aliases.append(alias)

		stem = Path(name).stem
		add(stem)
		add(stem.lower())

		for token in re.split(r"[^0-9A-Za-z]+", stem):
			if not token:
				continue
			add(token)
			add(token.lower())

		match = re.search(r"(\d+)$", stem)
		if match is not None:
			digits = match.group(1)
			add(digits)
			add(digits.zfill(2))
			add(str(int(digits)))

		return aliases

	def _build_pointcloud_index(self, pc_root: str) -> dict[str, str]:
		index: dict[str, str] = {}
		for file_name in sorted(os.listdir(pc_root)):
			if not file_name.lower().endswith(".las"):
				continue
			file_path = os.path.join(pc_root, file_name)
			for alias in self._point_id_aliases(file_name):
				index.setdefault(alias, file_path)
		return index

	def _resolve_pointcloud_file(self, pc_index: dict[str, str], point_id: str) -> str | None:
		for alias in self._point_id_aliases(point_id):
			file_path = pc_index.get(alias)
			if file_path is not None:
				return file_path
		return None

	def _collect_pairs(self) -> list[dict]:
		pairs: list[dict] = []
		for scene_name in sorted(os.listdir(self.base_dir)):
			scene_path = os.path.join(self.base_dir, scene_name)
			if not os.path.isdir(scene_path):
				continue

			gt_root = os.path.join(scene_path, "3-GroundTruth")
			if not os.path.isdir(gt_root):
				continue

			pc_dir_name = "2-AlignedPointCloud" if self.use_aligned_pc else "1-RawPointCloud"
			pc_root = os.path.join(scene_path, pc_dir_name)
			if not os.path.isdir(pc_root):
				continue
			pc_index = self._build_pointcloud_index(pc_root)

			for pair_name in sorted(os.listdir(gt_root)):
				pair_dir = os.path.join(gt_root, pair_name)
				if not os.path.isdir(pair_dir):
					continue

				ids = pair_name.split("-")
				if len(ids) != 2:
					continue
				src_id, dst_id = ids[0], ids[1]

				src_file = self._resolve_pointcloud_file(pc_index, src_id)
				dst_file = self._resolve_pointcloud_file(pc_index, dst_id)
				gt_file = os.path.join(pair_dir, "transformation.txt")

				if not (src_file and dst_file and os.path.exists(gt_file)):
					continue

				pairs.append(
					{
						"scene_name": scene_name,
						"pair_name": pair_name,
						"src_file": src_file,
						"dst_file": dst_file,
						"gt_file": gt_file,
					}
				)
		return pairs

	def _load_las_points(self, las_path: str) -> np.ndarray:
		cached = self._pc_cache.get(las_path)
		if cached is not None:
			return cached

		try:
			import laspy
		except ImportError as exc:
			raise ImportError("laspy is required. pip install laspy") from exc

		las = laspy.read(las_path)
		x = np.asarray(las.x, dtype=np.float64)
		y = np.asarray(las.y, dtype=np.float64)
		z = np.asarray(las.z, dtype=np.float64)
		
		#  astype(np.float32)
		pts = np.column_stack((x, y, z)) 
		
		self._pc_cache[las_path] = pts
		return pts

	def _nearest_neighbor(self, query: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		try:
			from scipy.spatial import cKDTree  # type: ignore

			tree = cKDTree(target)
			dists, inds = tree.query(query, k=1)
			return np.asarray(dists, dtype=np.float32), np.asarray(inds, dtype=np.int64)
		except Exception:
			pass

		# Fallback when scipy is unavailable: chunked brute-force nearest neighbor.
		chunk = 1024
		all_dists = np.empty((query.shape[0],), dtype=np.float32)
		all_inds = np.empty((query.shape[0],), dtype=np.int64)
		for beg in range(0, query.shape[0], chunk):
			end = min(beg + chunk, query.shape[0])
			q = query[beg:end]
			diff = q[:, None, :] - target[None, :, :]
			dist_sq = np.sum(diff * diff, axis=2)
			nn = np.argmin(dist_sq, axis=1)
			all_inds[beg:end] = nn
			all_dists[beg:end] = np.sqrt(dist_sq[np.arange(end - beg), nn])
		return all_dists, all_inds

	def _compute_fpfh_features(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		try:
			import open3d as o3d
		except ImportError as exc:
			raise ImportError(
				"open3d is required for WHUTLS FPFH matching. Install it with: pip install open3d"
			) from exc

		if pts.shape[0] == 0:
			raise RuntimeError("Cannot compute FPFH for an empty point cloud.")

		pcd = o3d.geometry.PointCloud()
		pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))

		if self.voxel_size > 0.0:
			pcd = pcd.voxel_down_sample(self.voxel_size)

		down_pts = np.asarray(pcd.points, dtype=np.float32)
		if down_pts.shape[0] < 16:
			raise RuntimeError(
				f"Too few points after voxel downsampling for FPFH extraction: {down_pts.shape[0]}"
			)

		pcd.estimate_normals(
			o3d.geometry.KDTreeSearchParamHybrid(
				radius=self.normal_radius,
				max_nn=self.normal_max_nn,
			)
		)
		feature = o3d.pipelines.registration.compute_fpfh_feature(
			pcd,
			o3d.geometry.KDTreeSearchParamHybrid(
				radius=self.feature_radius,
				max_nn=self.feature_max_nn,
			),
		)
		desc = np.asarray(feature.data, dtype=np.float32).T
		if desc.shape[0] != down_pts.shape[0]:
			raise RuntimeError(
				f"FPFH feature count mismatch: points={down_pts.shape[0]}, features={desc.shape[0]}"
			)
		return down_pts, desc

	def __len__(self) -> int:
		return len(self.pairs)

	def __getitem__(self, idx: int) -> dict:
		if idx < 0 or idx >= len(self.pairs):
			raise IndexError("Index out of range")

		pair = self.pairs[idx]
		trans_gt = np.loadtxt(pair["gt_file"], dtype=np.float64)

		pts_src = self._load_las_points(pair["src_file"])
		pts_dst = self._load_las_points(pair["dst_file"])

		kpts_src_all, fpfh_src = self._compute_fpfh_features(pts_src)
		kpts_dst_all, fpfh_dst = self._compute_fpfh_features(pts_dst)

		_, nn_s2t = self._nearest_neighbor(fpfh_src, fpfh_dst)
		_, nn_t2s = self._nearest_neighbor(fpfh_dst, fpfh_src)

		valid_matches = nn_t2s[nn_s2t] == np.arange(len(fpfh_src))

		kpts_src = kpts_src_all[valid_matches]
		kpts_dst = kpts_dst_all[nn_s2t[valid_matches]]

		if kpts_src.shape[0] < 16:
			raise RuntimeError(f"Too few matches for {pair['scene_name']}:{pair['pair_name']}")

		centroid = np.mean(kpts_src, axis=0)
		kpts_src_centered = (kpts_src - centroid).astype(np.float32)
		kpts_dst_centered = (kpts_dst - centroid).astype(np.float32)

		R_gt = trans_gt[:3, :3]
		t_gt = trans_gt[:3, 3]

		t_gt_new = R_gt @ centroid + t_gt - centroid

		trans_gt_new = np.eye(4, dtype=np.float32)
		trans_gt_new[:3, :3] = R_gt
		trans_gt_new[:3, 3] = t_gt_new

		return {
			"kpts_src": kpts_src_centered,
			"kpts_dst": kpts_dst_centered,
			"trans_gt": trans_gt_new,
			"scene_name": pair["scene_name"],
			"pair_name": pair["pair_name"],
			"num_corr": int(kpts_src_centered.shape[0]),
		}


@dataclass
class Args(RegistrationArgs):
	dir_dataset: str = ""
	max_pairs: int = -1
	log_interval: int = 1

	use_aligned_pc: bool = False
	max_points_per_cloud: int = 50000
	voxel_size: float = 0.8
	normal_radius: float = 1.6
	feature_radius: float = 4.0
	normal_max_nn: int = 30
	feature_max_nn: int = 100


def default_dataset_dir() -> str:
	repo_root = Path(__file__).resolve().parents[1]
	return str(repo_root / "data")


def main() -> None:
	args = tyro.cli(Args)

	if args.compat_mode and args.use_advanced:
		print("[WARN] compat_mode=True forces classic compatibility path; use_advanced=True is ignored.")
	if args.base_first_fallback and (not args.use_advanced):
		print("[WARN] base_first_fallback=True but use_advanced=False; fallback branch is unavailable.")
	if args.eval_mode == "online" and args.base_first_fallback:
		print("[INFO] In online mode, base-first fallback uses proxy inlier_ratio to detect failure.")

	dir_build = resolve_build_dir(args.dir_build, __file__)
	add_to_syspath(dir_build)
	pygram = load_pygram_module(dir_build)

	dataset_dir = args.dir_dataset if args.dir_dataset else default_dataset_dir()
	ds = WHUTLSDataset(
		base_dir=dataset_dir,
		use_aligned_pc=args.use_aligned_pc,
		max_points_per_cloud=args.max_points_per_cloud,
		voxel_size=args.voxel_size,
		normal_radius=args.normal_radius,
		feature_radius=args.feature_radius,
		normal_max_nn=args.normal_max_nn,
		feature_max_nn=args.feature_max_nn,
		seed=args.seed,
	)

	total = len(ds) if args.max_pairs < 0 else min(len(ds), int(args.max_pairs))
	num_succ = 0
	sum_rre = 0.0
	sum_rte = 0.0
	sum_rre_succ = 0.0
	sum_rte_succ = 0.0
	num_succ_pairs = 0
	sum_time = 0.0

	for i in range(total):
		data = ds[i]
		kpts_src, kpts_dst, trans_gt = data["kpts_src"], data["kpts_dst"], data["trans_gt"]
		kpts_src, kpts_dst = maybe_subsample_correspondences(
			np.asarray(kpts_src, dtype=np.float32),
			np.asarray(kpts_dst, dtype=np.float32),
			max_n=args.max_N,
			seed=args.seed + i,
			mode=args.limit_mode,
		)

		t0 = time.time()
		trans_pred, stats = run_registration(kpts_src, kpts_dst, args, pygram, trans_gt=trans_gt)
		dt_ms = (time.time() - t0) * 1000.0
		sum_time += dt_ms

		rre, rte = compute_transformation_error(trans_gt, trans_pred, pygram)
		sum_rre += rre
		sum_rte += rte
		is_succ = (rre < args.succ_rre_deg) and (rte < args.succ_rte)
		num_succ += int(is_succ)
		if is_succ:
			sum_rre_succ += rre
			sum_rte_succ += rte
			num_succ_pairs += 1

		if args.log_interval > 0 and (((i + 1) % args.log_interval == 0) or ((i + 1) == total)):
			rr = (num_succ / (i + 1)) * 100.0
			inlier_ratio = float(stats.get("inlier_ratio", 0.0))
			print(
				f"Processed item {i + 1}/{total}: scene={data['scene_name']}, pair={data['pair_name']}, "
				f"corr={data['num_corr']}, time={dt_ms:.3f} ms, rre={rre:.3f} deg, rte={rte:.4f}, "
				f"succ={is_succ}, inlier={inlier_ratio * 100:.1f}%, RR={rr:.3f}%"
			)

	mean_rre = sum_rre / max(total, 1)
	mean_rte = sum_rte / max(total, 1)
	mean_time = sum_time / max(total, 1)

	print("\n========== WHUTLS Summary ==========")
	print(f"Pairs: {total}, RR: {(num_succ / max(total, 1)) * 100:.3f}%")
	print(f"RE mean (all): {mean_rre:.4f} deg")
	print(f"TE mean (all): {mean_rte:.6f}")
	print(f"Average runtime: {mean_time:.3f} ms")
	if num_succ_pairs > 0:
		print(f"RE mean (success): {sum_rre_succ / num_succ_pairs:.4f} deg")
		print(f"TE mean (success): {sum_rte_succ / num_succ_pairs:.6f}")


if __name__ == "__main__":
	main()

