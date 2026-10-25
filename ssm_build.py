# coding = utf-8
"""
SSM 构建脚本 — 从 CTPelvic1K dataset6 正常骨盆 CT 解剖 mask 构建统计形状模型。

步骤:
1. 读取 4-label 解剖 mask (1=sacrum, 2=right_hip, 3=left_hip, 4=lumbar_vertebra)
2. 合并骨骼 label 为 binary mask，提取表面网格 (Marching Cubes)
3. 统一点数采样 + 最近邻对齐到参考模板
4. Generalized Procrustes Analysis (GPA) 消除平移/旋转/尺度差异
5. PCA 分析得到平均形状和主变形模式
6. 保存 SSM 模型 (.pkl) 并输出可视化报告

Usage:
    python ssm_build.py --mask-dir ipcai2021_dataset6_Anonymized --output-dir output/ssm
    python ssm_build.py --help
"""
import os, sys, glob, argparse, time
import numpy as np
from scipy.ndimage import label as nd_label, binary_fill_holes
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from scipy.spatial import KDTree
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(__file__))


# ──────────────────────────────────────────────
# 1a. 简易 Procrustes 实现 (替代 scipy.spatial.procrustes)
# ──────────────────────────────────────────────

def procrustes_analysis(X, Y):
    """
    Compute Generalized Procrustes Analysis between two point sets.
    
    Returns:
        X_aligned: aligned X (same shape as input)
        distance: Procrustes distance (sum of squared differences)
    """
    # Center both shapes
    X_centered = X - X.mean(axis=0)
    Y_centered = Y - Y.mean(axis=0)
    
    # Scale to unit size (for scale invariance)
    X_norm = np.sqrt((X_centered**2).sum())
    Y_norm = np.sqrt((Y_centered**2).sum())
    
    if X_norm < 1e-10 or Y_norm < 1e-10:
        return X.copy(), 0.0
    
    X_scaled = X_centered / X_norm
    Y_scaled = Y_centered / Y_norm
    
    # SVD for rotation
    U, S, Vt = np.linalg.svd(X_scaled.T @ Y_scaled)
    R = Vt.T @ U.T
    
    # Check for reflection (det = -1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Align X to Y's reference frame
    X_aligned = (X_scaled @ R) * Y_norm + Y.mean(axis=0)
    
    # Procrustes distance
    distance = np.sqrt(((X_aligned - Y)**2).sum())
    
    return X_aligned, distance


# ──────────────────────────────────────────────
# 1. 网格提取
# ──────────────────────────────────────────────

def extract_bone_mesh(mask_image, target_n_verts=5000):
    """
    从解剖 mask 提取整体骨盆表面网格（合并 sacrum + left_hip + right_hip）。
    
    Args:
        mask_image: SimpleITK 图像 (4-label)
        target_n_verts: 目标顶点数
    
    Returns:
        vertices: (N,3) ndarray
        faces: (M,3) ndarray (用于后续处理)
    """
    arr = sitk.GetArrayFromImage(mask_image)
    spacing = mask_image.GetSpacing()
    
    # 合并骨骼标签: 1+2+3+sacrum, 4=lumbar 可选项
    # 完整骨盆: 1(sacrum)+2(right_hip)+3(left_hip) 
    bone_mask = ((arr == 1) | (arr == 2) | (arr == 3)).astype(np.uint8)
    
    # 最大连通区域过滤
    labeled, n_components = nd_label(bone_mask)
    if n_components == 0:
        return None, None
    
    sizes = np.array([(labeled == i).sum() for i in range(1, n_components + 1)])
    largest_label = np.argmax(sizes) + 1
    bone_mask = (labeled == largest_label).astype(np.uint8)
    
    # 填充孔洞
    bone_mask = binary_fill_holes(bone_mask)
    
    try:
        from skimage import measure
        verts, faces, normals, _ = measure.marching_cubes(
            bone_mask.astype(np.int8), 
            level=0.5,
            spacing=spacing[::-1],  # z,y,x → x,y,z
            allow_degenerate=False,
            method='lewiner'
        )
    except Exception as e:
        print(f"  Warning: marching_cubes failed - {e}")
        return None, None
    
    return verts, faces


def sample_mesh_equally(vertices, faces, n_points):
    """基于三角形面积的均匀采样"""
    if len(vertices) < n_points or n_points <= 0:
        return vertices[:max(len(vertices), 1)]
    
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        samples, _ = trimesh.sample.sample_surface(mesh, n_points)
        return samples
    except ImportError:
        # Fallback: 随机采样
        rng = np.random.RandomState(42)
        indices = rng.choice(len(vertices), size=min(n_points, len(vertices)), replace=True)
        return vertices[indices]


def create_point_correspondence(templates, target_n_points=4096):
    """
    创建点云对应关系：以模板为参考，其他病例最近邻投影到模板上。
    
    Args:
        templates: list of (verts_i, faces_i) tuples
    
    Returns:
        point_clouds: (N_samples, N_points, 3) array
        reference_template: first template's sampled points
    """
    if not templates:
        raise ValueError("No valid templates provided")
    
    # 采样第一个作为参考模板
    ref_verts, ref_faces = templates[0]
    reference_points = sample_mesh_equally(ref_verts, ref_faces, target_n_points)
    
    point_clouds = [reference_points]
    
    for i in range(1, len(templates)):
        verts, faces = templates[i]
        if verts is None or len(verts) == 0:
            point_clouds.append(reference_points.copy())
            continue
        
        # 先均匀采样源网格
        src_samples = sample_mesh_equally(verts, faces, target_n_points * 3)
        
        # 最近邻投影到参考模板
        tree = KDTree(src_samples)
        distances, indices = tree.query(reference_points)
        projected = src_samples[indices]
        
        point_clouds.append(projected)
    
    return np.array(point_clouds)  # (N, N_points, 3)


# ──────────────────────────────────────────────
# 2. Procrustes 分析
# ──────────────────────────────────────────────

def generalized_procrustes_analysis(point_clouds):
    """
    Generalized Procrustes Analysis (GPA) — 多轮迭代对齐所有形状到累积均值。
    
    Args:
        point_clouds: (N, P, 3) 已采样且建立了对应关系的点云
    
    Returns:
        aligned_clouds: (N, P, 3) 对齐后的点云
        mean_shape: (P, 3) 平均形状
        procrustes_distances: list of total Procrustes distance per iteration
    """
    N, P, _ = point_clouds.shape
    current_shapes = point_clouds.copy()
    
    max_iter = 50
    tol = 1e-6
    distances = []
    
    for iteration in range(max_iter):
        # 计算当前平均形状
        mean_shape = np.mean(current_shapes, axis=0)
        
        total_dist = 0.0
        aligned_batch = []
        
        for i in range(N):
            # Procrustes 对齐到当前均值 (使用自定义实现)
            aligned, dist = procrustes_analysis(current_shapes[i], mean_shape)
            
            aligned_batch.append(aligned)
            total_dist += dist
        
        distances.append(total_dist)
        current_shapes = np.array(aligned_batch)
        
        # 检查收敛
        if total_dist < tol:
            print(f"  GPA converged at iteration {iteration}, total_distance={total_dist:.6f}")
            break
    
    mean_shape = np.mean(current_shapes, axis=0)
    
    return current_shapes, mean_shape, distances


# ──────────────────────────────────────────────
# 3. PCA 分析 & SSM 保存
# ──────────────────────────────────────────────

def perform_pca_analysis(aligned_clouds):
    """
    对对齐后的点云进行 PCA 分析。
    
    Returns:
        pca: fitted sklearn PCA
        eigenvalues: principal component variances
        explained_variance_ratio: variance explained by each PC
    """
    N, P, _ = aligned_clouds.shape
    
    # Flatten to (N, P*3)
    data = aligned_clouds.reshape(N, -1)
    
    # Standardize (center is implicit in Procrustes, but scale matters)
    scaler = StandardScaler(with_mean=False)
    data_scaled = scaler.fit_transform(data)
    
    # PCA
    pca = PCA()
    pca.fit(data_scaled)
    
    return pca


def save_ssm(pca, mean_shape, original_clouds, output_dir):
    """保存 SSM 模型及相关信息"""
    os.makedirs(output_dir, exist_ok=True)
    
    info = {
        'mean_shape': mean_shape,                    # (P, 3)
        'components_': pca.components_,               # (n_components, P*3)
        'explained_variance_': pca.explained_variance_,
        'explained_variance_ratio_': pca.explained_variance_ratio_,
        'mean': pca.mean_,                            # (P*3,)
        'n_subjects': len(original_clouds),
        'n_points_per_subject': mean_shape.shape[0],
        'voxel_spacing_mm': None,                     # 可在构建时记录
    }
    
    pkl_path = os.path.join(output_dir, 'pelvic_ssm.pkl')
    with open(pkl_path, 'wb') as f:
        np.savez_compressed(pkl_path.replace('.pkl', '.npz'), **{
            k: v if not isinstance(v, (np.ndarray)) else v 
            for k, v in info.items()
        })
    
    # 重建前 K 个主成分的可视化数据（可选）
    cumulative_var = np.cumsum(info['explained_variance_ratio_'])
    
    report_lines = [
        "=== Pelvic SSM Construction Report ===",
        f"N subjects: {info['n_subjects']}",
        f"Points per subject: {info['n_points_per_subject']}",
        "",
        "Cumulative variance explained:",
    ]
    
    for i, ratio in enumerate(info['explained_variance_ratio_']):
        if i < 20:  # Only show first 20 PCs
            cum_var = cumulative_var[i]
            marker = " <-- 95% threshold" if cum_var >= 0.95 else ""
            report_lines.append(f"  PC{i+1}: {ratio:.4f} (cumulative: {cum_var:.4f}){marker}")
    
    report_lines.append("")
    k_95 = np.where(cumulative_var >= 0.95)[0][0] + 1 if 0.95 in cumulative_var else len(cumulative_var)
    report_lines.append(f"Top {k_95} PCs explain ≥95% of shape variation")
    
    report_path = os.path.join(output_dir, 'ssm_report.txt')
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    return pkl_path, report_path


# ──────────────────────────────────────────────
# 4. 主流程
# ──────────────────────────────────────────────

def build_ssm_from_masks(mask_dir, output_dir, n_points=4096, max_subjects=None):
    """
    完整 SSM 构建流程。
    
    Args:
        mask_dir: 存放 4-label anatomical mask 的目录
        output_dir: 输出目录
        n_points: 每块网格的目标点数
        max_subjects: 限制处理的病例数（None=全部）
    """
    start_time = time.time()
    
    # Step 1: 加载所有 mask
    mask_files = sorted(glob.glob(os.path.join(mask_dir, '*mask*.nii.gz')))
    if not mask_files:
        raise FileNotFoundError(f"No mask files found in {mask_dir}")
    
    print(f"Found {len(mask_files)} anatomical masks")
    
    if max_subjects:
        mask_files = mask_files[:max_subjects]
        print(f"Limited to {max_subjects} subjects")
    
    # Step 2: 提取网格
    templates = []
    case_ids = []
    
    for mask_file in tqdm(mask_files, desc="Extracting meshes"):
        case_id = os.path.basename(mask_file).split('_')[0] + '_' + os.path.basename(mask_file).split('_')[1]
        case_ids.append(case_id)
        
        try:
            mask_img = sitk.ReadImage(mask_file)
            verts, faces = extract_bone_mesh(mask_img, n_points)
            
            if verts is not None and len(verts) > 100:
                templates.append((verts, faces))
            else:
                print(f"  Skipping {case_id}: too few vertices ({len(verts) if verts is not None else 0})")
                templates.append((None, None))
                
        except Exception as e:
            print(f"  Error loading {mask_file}: {e}")
            templates.append((None, None))
    
    valid_count = sum(1 for v, _ in templates if v is not None)
    print(f"\nValid meshes: {valid_count}/{len(templates)}")
    
    if valid_count < 5:
        raise ValueError(f"Not enough valid meshes for SSM (got {valid_count}, need >=5)")
    
    print(f"\nProceeding with {valid_count} valid subjects...")
    
    # Step 3: 创建点云对应关系
    print(f"\nCreating point correspondence (target {n_points} points)...")
    point_clouds = create_point_correspondence(templates, n_points)
    print(f"Point clouds shape: {point_clouds.shape}")
    
    # Step 4: Procrustes 分析
    print("\nRunning Generalized Procrustes Analysis...")
    aligned_clouds, mean_shape, distances = generalized_procrustes_analysis(point_clouds)
    print(f"Final alignment distance: {distances[-1]:.4f}")
    
    # Step 5: PCA 分析
    print("\nRunning PCA analysis...")
    pca = perform_pca_analysis(aligned_clouds)
    
    cumulative_var = np.cumsum(pca.explained_variance_ratio_)
    k_95 = int(np.where(cumulative_var >= 0.95)[0][-1] + 1) if np.any(cumulative_var >= 0.95) else len(cumulative_var)
    k_99 = int(np.where(cumulative_var >= 0.99)[0][-1] + 1) if np.any(cumulative_var >= 0.99) else len(cumulative_var)
    
    print(f"\nPCs for 95% variance: {k_95}")
    print(f"PCs for 99% variance: {k_99}")
    print(f"Total variance explained by top 10 PCs: {cumulative_var[:10].sum():.4f}")
    
    # Step 6: 保存
    pkl_path, report_path = save_ssm(pca, mean_shape, point_clouds, output_dir)
    
    elapsed = round(time.time() - start_time, 1)
    
    print(f"\n{'='*50}")
    print(f"SSM saved to: {pkl_path}")
    print(f"Report saved to: {report_path}")
    print(f"Total time: {elapsed}s")
    
    return pkl_path, report_path


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pelvis SSM 构建")
    parser.add_argument('--mask-dir', default='ipcai2021_dataset6_Anonymized',
                        help='CTPelvic1K dataset6 4-label mask 目录路径')
    parser.add_argument('--output-dir', default='output/ssm',
                        help='SSM 输出目录')
    parser.add_argument('--n-points', type=int, default=4096,
                        help='每块网格的目标点数 (默认 4096)')
    parser.add_argument('--max-subjects', type=int, default=None,
                        help='最大处理病例数 (None=全部)')
    args = parser.parse_args()
    
    pkl_path, report_path = build_ssm_from_masks(
        args.mask_dir, args.output_dir,
        n_points=args.n_points,
        max_subjects=args.max_subjects
    )
