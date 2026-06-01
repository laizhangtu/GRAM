import os
from fnmatch import fnmatch

import numpy as np


class TDMatchFCGFAndFPFHDataset:
	def __init__(self, base_dir: str, dataset_type: str = "3DMatch", descriptor_type: str = "fcgf"):
		self.base_dir = base_dir
		self.dataset_type = dataset_type
		self.descriptor_type = descriptor_type
		self.dataset_path = os.path.join(base_dir, dataset_type, f"all_{descriptor_type}")
		if not os.path.exists(self.dataset_path):
			raise ValueError(f"Dataset path does not exist: {self.dataset_path}")
		self.matching_pairs = self._load_matching_pairs()

	def _load_matching_pairs(self):
		matching_pairs = []
		target_corr_name = "@corr_fcgf.txt" if self.descriptor_type == "fcgf" else "@corr.txt"

		for scene_dir in sorted(os.listdir(self.dataset_path)):
			scene_path = os.path.join(self.dataset_path, scene_dir)
			if not os.path.isdir(scene_path):
				continue

			for file_name in sorted(os.listdir(scene_path)):
				if not file_name.endswith(target_corr_name):
					continue

				base_name = file_name.split("@")[0]
				corr_file = os.path.join(scene_path, file_name)
				if self.descriptor_type == "fcgf":
					gtmat_file = os.path.join(scene_path, f"{base_name}@GTmat_fcgf.txt")
				else:
					gtmat_file = os.path.join(scene_path, f"{base_name}@GTmat.txt")

				if os.path.exists(corr_file) and os.path.exists(gtmat_file):
					matching_pairs.append({
						"corr_file": corr_file,
						"gtmat_file": gtmat_file,
					})

		return matching_pairs

	def __len__(self):
		return len(self.matching_pairs)

	def __getitem__(self, idx):
		if idx < 0 or idx >= len(self.matching_pairs):
			raise IndexError("Index out of range")

		pair_info = self.matching_pairs[idx]
		correspondences = np.loadtxt(pair_info["corr_file"], delimiter=" ")
		trans_gt = np.loadtxt(pair_info["gtmat_file"], delimiter=" ")
		return {
			"kpts_src": correspondences[:, :3],
			"kpts_dst": correspondences[:, 3:],
			"trans_gt": trans_gt,
		}


def normalize_dataname(dataname: str) -> str:
	lowered = dataname.lower()
	if lowered == "3dmatch":
		return "3DMatch"
	if lowered == "3dlomatch":
		return "3DLoMatch"
	raise ValueError(f"Invalid dataname: {dataname}. Expected '3DMatch' or '3DLoMatch'.")


class KITTICorrDataset:
	def __init__(
		self,
		base_dir: str,
		descriptor_type: str = "fpfh",
		dataset_pattern: str = "kitti_*",
	):
		self.base_dir = base_dir
		self.descriptor_type = descriptor_type
		self.dataset_pattern = dataset_pattern
		self.dataset_roots = self._resolve_dataset_roots()
		if not self.dataset_roots:
			raise ValueError(
				f"No KITTI dataset folders matched pattern '{self.dataset_pattern}' under {self.base_dir}."
			)
		self.matching_pairs = self._load_matching_pairs()

	def _resolve_dataset_roots(self):
		roots = []
		candidates = [self.base_dir, os.path.join(self.base_dir, "KITTI")]
		seen = set()
		for parent in candidates:
			if not os.path.isdir(parent):
				continue
			for name in sorted(os.listdir(parent)):
				full_path = os.path.join(parent, name)
				if not os.path.isdir(full_path):
					continue
				if not fnmatch(name, self.dataset_pattern):
					continue
				real = os.path.realpath(full_path)
				if real in seen:
					continue
				seen.add(real)
				roots.append(full_path)
		return roots

	def _load_matching_pairs(self):
		pairs = []
		corr_name = f"{self.descriptor_type}@corr.txt"
		gt_name = f"{self.descriptor_type}@gtmat.txt"

		for dataset_root in self.dataset_roots:
			for pair_id in sorted(os.listdir(dataset_root), key=lambda x: int(x) if x.isdigit() else x):
				pair_dir = os.path.join(dataset_root, pair_id)
				if not os.path.isdir(pair_dir):
					continue
				corr_file = os.path.join(pair_dir, corr_name)
				gtmat_file = os.path.join(pair_dir, gt_name)
				if os.path.exists(corr_file) and os.path.exists(gtmat_file):
					pairs.append(
						{
							"dataset_name": os.path.basename(dataset_root),
							"pair_id": pair_id,
							"corr_file": corr_file,
							"gtmat_file": gtmat_file,
						}
					)
		return pairs

	def __len__(self):
		return len(self.matching_pairs)

	def __getitem__(self, idx):
		if idx < 0 or idx >= len(self.matching_pairs):
			raise IndexError("Index out of range")

		pair_info = self.matching_pairs[idx]
		correspondences = np.loadtxt(pair_info["corr_file"], delimiter=" ")
		trans_gt = np.loadtxt(pair_info["gtmat_file"], delimiter=" ")
		return {
			"kpts_src": correspondences[:, :3],
			"kpts_dst": correspondences[:, 3:],
			"trans_gt": trans_gt,
			"dataset_name": pair_info["dataset_name"],
			"pair_id": pair_info["pair_id"],
		}
