# coding = utf-8
"""
单侧髂骨统计形状模型（hemipelvis SSM）。

动机：论文 Stage II 直接把健侧镜像作为患侧模板，但人体天然左右不对称，
镜像模板在髂骨翼/髋臼等区域会偏离真实解剖，导致复位旋转误差偏大。
这里用 CTPelvic1K dataset6 的正常骨盆解剖 mask 建立单侧髂骨 SSM，
在 Stage II 中作为镜像模板的形状先验（mirror + SSM）。

构建：
    python ssm_hemi.py --mask-dir 02_AnatomyCT/CTPelvic1K_data/ipcai2021_dataset6_Anonymized \
        --output output/ssm_hemi/pelvic_hemi_ssm.npz

单侧髂骨模型的位姿约定：所有样本先按质心 x 符号反射到 +x 一侧，
使左右髂骨共享同一形状空间；GPA 对齐后做 PCA。
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ──────────────────────────────────────────────
# 几何工具
# ──────────────────────────────────────────────

def kabsch(P, Q):
    """求使 P 对齐到 Q 的旋转 R 与平移 t（无缩放）"""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def pca_frame(points):
    """点云的主轴坐标系（列向量，按特征值降序）"""
    c = points.mean(axis=0)
    cov = np.cov((points - c).T)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    return c, V[:, order]


def align_initial(points, ref):
    """
    用 PCA 主轴做粗对齐：枚举 4 种轴向翻转（保持右手系），
    取最近邻 RMS 最小者。
    """
    cp, Vp = pca_frame(points)
    cr, Vr = pca_frame(ref)

    best = None
    for s in (1, -1):
        signs = np.diag([1.0, s, s * np.sign(np.linalg.det(Vr @ Vp.T))])
        R = Vr @ signs @ Vp.T
        if np.linalg.det(R) < 0:
            continue
        moved = (points - cp) @ R.T + cr
        d = cKDTree(ref).query(moved, k=1)[0]
        score = np.mean(np.sort(d)[: int(0.9 * len(d))])
        if best is None or score < best[0]:
            best = (score, moved)
    return best[1]


def icp_align(points, ref, iters=20, trim=0.85):
    """点到点 ICP（Kabsch + 最近邻），trim 只使用最近的一部分点对"""
    tree = cKDTree(ref)
    cur = align_initial(points, ref)
    for _ in range(iters):
        d, idx = tree.query(cur, k=1)
        n = max(3, int(trim * len(d)))
        keep = np.argsort(d)[:n]
        R, t = kabsch(cur[keep], ref[idx][keep])
        cur = cur @ R.T + t
    return cur


def mirror_to_positive_x(points):
    """把质心在 -x 侧的样本反射到 +x 侧，统一左右髂骨的形状空间"""
    pts = np.array(points, dtype=np.float64, copy=True)
    if pts[:, 0].mean() < 0:
        pts[:, 0] *= -1.0
    return pts


def gpa_normalized(shapes, iters=60, tol=1e-9):
    """
    Generalized Procrustes Analysis（旋转 + 平移，尺度固定）。

    先把每个样本中心化并缩放到单位 RMS，再只做旋转对齐，
    避免"每次用当前均值的尺度重缩放"导致的尺度坍缩。
    样本之间已由稠密表面投影建立了点对应。

    Args:
        shapes: (N, P, 3)
    Returns:
        aligned: (N, P, 3) 单位 RMS 的对齐样本
        mean_shape: (P, 3) 单位 RMS 的平均形状
        scale_mm: 平均 RMS 半径（mm），用于把模型恢复到物理尺度
    """
    scales = []
    normed = []
    for s in shapes:
        c = s.mean(axis=0)
        centered = s - c
        rms = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        scales.append(rms)
        normed.append(centered / max(rms, 1e-9))
    normed = np.array(normed)

    mean = normed.mean(axis=0)
    mean -= mean.mean(axis=0)
    prev = np.inf

    for _ in range(iters):
        aligned = np.empty_like(normed)
        for i, s in enumerate(normed):
            R, _ = kabsch(s, mean)
            aligned[i] = s @ R.T
        mean_new = aligned.mean(axis=0)
        mean_new -= mean_new.mean(axis=0)
        delta = np.linalg.norm(mean_new - mean) / max(np.linalg.norm(mean), 1e-9)
        normed, mean = aligned, mean_new
        if delta < tol or abs(prev - delta) < 1e-12:
            break
        prev = delta

    return normed, mean, float(np.mean(scales))


# ──────────────────────────────────────────────
# 从 4-label mask 提取单侧髂骨表面并均匀采样
# ──────────────────────────────────────────────

def extract_label_surface(mask_img, label, min_voxels=2000):
    from skimage import measure

    arr = sitk.GetArrayFromImage(mask_img)
    spacing = mask_img.GetSpacing()  # (x, y, z)

    binary = (arr == label).astype(np.uint8)
    if binary.sum() < min_voxels:
        return None, None

    lab, n = nd_label(binary)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        binary = (lab == sizes.argmax()).astype(np.int8)
    else:
        binary = binary.astype(np.int8)

    # skimage marching_cubes 的 spacing 按数组轴顺序 (z, y, x)
    verts, faces, _, _ = measure.marching_cubes(
        binary, level=0.5, spacing=spacing[::-1], allow_degenerate=False)
    return verts, faces


def sample_surface(verts, faces, n_points):
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        samples, _ = trimesh.sample.sample_surface(mesh, n_points)
        return np.asarray(samples, dtype=np.float64)
    except ImportError:
        rng = np.random.RandomState(0)
        return verts[rng.choice(len(verts), size=n_points, replace=True)]


# ──────────────────────────────────────────────
# 构建
# ──────────────────────────────────────────────

def build_hemi_ssm(mask_dir, output_path, n_points=2048, n_pc=15,
                   max_subjects=None, dense_points=150000, verbose=True):
    start = time.time()
    mask_files = sorted(glob.glob(os.path.join(mask_dir, '*mask*.nii.gz')))
    if not mask_files:
        raise FileNotFoundError(f'No mask files found in {mask_dir}')
    if max_subjects:
        mask_files = mask_files[:max_subjects]

    # dataset6 的 4-label: 1=sacrum, 2=left hip, 3=right hip, 4=lumbar
    hip_labels = (2, 3)

    # 参考样本：取第一个病例中体积较大的髋骨，采样出对应点模板
    ref_verts, ref_faces = None, None
    ref_img = sitk.ReadImage(mask_files[0])
    for lab in hip_labels:
        verts, faces = extract_label_surface(ref_img, lab)
        if verts is not None and (ref_verts is None or len(verts) > len(ref_verts)):
            ref_verts, ref_faces = verts, faces
    if ref_verts is None:
        raise ValueError('参考病例中未找到髋骨')
    ref_verts = mirror_to_positive_x(ref_verts)
    ref_points = sample_surface(ref_verts, ref_faces, n_points)

    specimens = []
    for mf in mask_files:
        try:
            img = sitk.ReadImage(mf)
        except Exception as exc:
            if verbose:
                print(f'  skip {os.path.basename(mf)}: {exc}')
            continue
        for lab in hip_labels:
            verts, faces = extract_label_surface(img, lab)
            if verts is None:
                continue
            verts = mirror_to_positive_x(verts)
            # 稠密表面点用于最近邻投影，避免 mesh 常驻内存
            dense = sample_surface(verts, faces, dense_points)
            # 粗刚体对齐（PCA 主轴 + ICP）后再投影，保证对应点落在同一解剖区域
            sub_idx = np.linspace(0, len(verts) - 1,
                                  min(len(verts), 4096)).astype(np.int64)
            moved_sub = icp_align(verts[sub_idx], ref_points)
            R, t = kabsch(verts[sub_idx], moved_sub)
            dense = dense @ R.T + t
            _, idx = cKDTree(dense).query(ref_points, k=1)
            specimens.append(dense[idx])
        if verbose and len(specimens) % 20 == 0:
            print(f'  loaded {len(specimens)} hemipelves ...', flush=True)

    if len(specimens) < 10:
        raise ValueError(f'Not enough hemipelves for SSM: {len(specimens)}')

    if verbose:
        print(f'Collected {len(specimens)} hemipelves, running GPA ...', flush=True)

    aligned, mean_norm, scale_mm = gpa_normalized(np.array(specimens))

    # PCA（单位 RMS 空间，之后再乘 scale_mm 恢复到 mm）
    flat = aligned.reshape(len(aligned), -1)
    centered = flat - mean_norm.reshape(-1)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_pc, len(S))
    components = Vt[:k]
    variance_all = (S ** 2) / max(len(aligned) - 1, 1) * (scale_mm ** 2)
    variance = variance_all[:k]
    std = np.sqrt(np.maximum(variance, 1e-12))
    ratio = variance / variance_all.sum()

    mean_shape = mean_norm * scale_mm

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    np.savez_compressed(
        output_path,
        mean_shape=mean_shape.astype(np.float32),
        components=components.astype(np.float32),
        std=std.astype(np.float32),
        explained_variance_ratio=ratio.astype(np.float32),
        scale_mm=float(scale_mm),
        n_subjects=len(specimens),
        n_points=n_points,
    )

    if verbose:
        print(f'\nSSM saved: {output_path}')
        print(f'  subjects: {len(specimens)}  points: {n_points}  PCs: {k}')
        print(f'  scale_mm: {scale_mm:.1f}  mean rms size: '
              f'{np.sqrt(np.mean(np.sum((mean_shape - mean_shape.mean(0)) ** 2, axis=1))):.1f} mm')
        print(f'  cumulative variance (first 10): {np.cumsum(ratio)[:10].round(4)}')
        print(f'  elapsed: {time.time() - start:.1f}s')

    return output_path


# ──────────────────────────────────────────────
# 推断：把个体化模板拟合到给定点云
# ──────────────────────────────────────────────

class HemiSSM:
    """
    加载 hemipelvis SSM，并提供"拟合到观测点云"的能力。

    fit(target, n_pc) 返回同一坐标系下的 SSM 实例点云：
      n_pc = 0  → 只做刚体对齐（群体平均形状，用于 SSM-only 消融）
      n_pc > 0  → 额外解形状系数 b（mirror+SSM 混合模板）

    构建时所有样本都被反射到 +x 侧；患者的目标模板可能位于 -x 侧，
    刚体 ICP 无法完成反射，因此 fit 会同时尝试原始与镜像 x 两种视图并取优。
    """

    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f'HemiSSM not found: {path}')
        data = np.load(path, allow_pickle=True)
        self.mean = np.asarray(data['mean_shape'], dtype=np.float64)
        self.components = np.asarray(data['components'], dtype=np.float64)
        self.std = np.asarray(data['std'], dtype=np.float64)
        self.explained_variance_ratio = np.asarray(
            data['explained_variance_ratio'], dtype=np.float64)
        self.n_points = self.mean.shape[0]
        self.n_modes = self.components.shape[0]
        # 每单位 b 对形状的位移（mm），形状 (3P, k)
        self.modes = (self.components * self.std[:, None]).T
        self.mean_flat = self.mean.reshape(-1)

        # 镜像 x 视图（用于目标模板位于另一侧的情形）
        flip = np.ones((self.n_points, 3))
        flip[:, 0] = -1.0
        self.mean_mirror = self.mean * flip
        self.modes_mirror = self.modes.reshape(self.n_points, 3, -1) * flip[:, :, None]
        self.modes_mirror = self.modes_mirror.reshape(self.modes.shape)

    @staticmethod
    def shape_from_b(mean_flat, modes, b):
        return (mean_flat + modes[:, :len(b)] @ b).reshape(-1, 3)

    def _fit_view(self, target, mean, modes, n_pc, lam_rel, clip_sd, iters):
        k = min(n_pc, self.n_modes)
        model = mean.copy()
        # 初始位姿：PCA 主轴 + ICP
        moved = icp_align(model, target)
        R, t = kabsch(model, moved)
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = R, t

        for _ in range(iters):
            inv = np.linalg.inv(G)
            tgt_can = target @ inv[:3, :3].T + inv[:3, 3]
            d, idx = cKDTree(tgt_can).query(model, k=1)

            n_keep = max(3, int(0.85 * len(d)))
            keep = np.argsort(d)[:n_keep]
            R, t = kabsch(model[keep], tgt_can[idx][keep])
            dG = np.eye(4)
            dG[:3, :3], dG[:3, 3] = R, t
            G = G @ dG

            if k == 0:
                continue

            y = tgt_can[idx]
            X = modes[:, :k]
            scale = np.mean(np.diag(X.T @ X))
            A = X.T @ X + lam_rel * scale * np.eye(k)
            b = np.linalg.solve(A, X.T @ (y.reshape(-1) - mean.reshape(-1)))
            b = np.clip(b, -clip_sd * self.std[:k], clip_sd * self.std[:k])
            model = self.shape_from_b(mean.reshape(-1), modes, b)

        fitted = model @ G[:3, :3].T + G[:3, 3]
        # 拟合质量：最近邻距离的 90% 分位（越小越好）
        dist = cKDTree(target).query(fitted, k=1)[0]
        return fitted, float(np.percentile(dist, 90))

    def fit(self, target_points, n_pc=10, lam_rel=0.02, clip_sd=3.0, iters=12,
            auto_side=True, verbose=False):
        target = np.asarray(target_points, dtype=np.float64)
        candidates = [self._fit_view(target, self.mean, self.modes, n_pc,
                                     lam_rel, clip_sd, iters)]
        if auto_side:
            candidates.append(self._fit_view(target, self.mean_mirror,
                                             self.modes_mirror, n_pc,
                                             lam_rel, clip_sd, iters))
        fitted, score = min(candidates, key=lambda c: c[1])
        if verbose:
            print(f'  SSM fit: n_pc={min(n_pc, self.n_modes)}, score={score:.2f} mm')
        return fitted

    def apply_to_dense(self, dense_points, n_pc=10, k_smooth=64, max_disp=6.0):
        """
        把 SSM 形状先验施加到稠密的患者模板上。

        Stage II 的 RANSAC 粗配准与断面提取都依赖稠密表面点云（患者健侧镜像
        通常有数万点），直接换成稀疏的 SSM 点云会让小碎片配准失效。这里
        先拟合 SSM 实例，再把"稠密点 → SSM 表面"的位移场做 kNN 平滑后
        叠加回稠密点云，从而在保持密度与患者局部解剖细节的前提下注入
        统计形状先验。

        位移场只保留低频成分并限幅：SSM 平均形状不包含患者的局部解剖
        细节（髋臼缘、髂骨翼纹理），这些区域的原始位移会达到数十毫米，
        直接叠加会破坏模板几何并导致 RANSAC 失败。

        Args:
            dense_points: (N,3) 患者镜像模板（稠密）
            n_pc: 0 表示只用群体平均形状（刚体拟合），>0 表示解形状系数
            k_smooth: 位移场平滑邻域大小
            max_disp: 单点位移上限（mm）
        Returns:
            (N,3) 带 SSM 先验的稠密模板
        """
        dense = np.asarray(dense_points, dtype=np.float64)
        fitted = self.fit(dense, n_pc=n_pc)

        _, idx = cKDTree(fitted).query(dense, k=1)
        disp = fitted[idx] - dense

        _, nbr = cKDTree(dense).query(dense, k=min(k_smooth, len(dense)))
        disp = disp[nbr].mean(axis=1)

        norm = np.linalg.norm(disp, axis=1, keepdims=True)
        damp = np.minimum(1.0, max_disp / np.maximum(norm, 1e-9))
        disp *= damp
        return dense + disp


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='单侧髂骨 SSM 构建')
    parser.add_argument('--mask-dir',
                        default='02_AnatomyCT/CTPelvic1K_data/ipcai2021_dataset6_Anonymized')
    parser.add_argument('--output', default='output/ssm_hemi/pelvic_hemi_ssm.npz')
    parser.add_argument('--n-points', type=int, default=2048)
    parser.add_argument('--n-pc', type=int, default=15)
    parser.add_argument('--max-subjects', type=int, default=None)
    args = parser.parse_args()

    build_hemi_ssm(args.mask_dir, args.output, n_points=args.n_points,
                   n_pc=args.n_pc, max_subjects=args.max_subjects)
