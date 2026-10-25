# coding = utf-8
import os, copy
import numpy as np
import vtk
import open3d as o3d
import SimpleITK as sitk
import screw_program_for_software.screw_setting as screw_setting
import matplotlib.pyplot as plt
from tqdm import tqdm

"""
    fracture zone identification 
"""
device = "cuda"  # will be overridden by torch if used

random_seed = 123


# ============================================================
# P2: 断面匹配阈值（论文 Eq.(5)(6)：d3 < eps_d 且 d4 > eps_r）
# 论文 Table I 未给出这两个值，此处按 CT 网格分辨率与配对断面的实测间距标定。
# ============================================================
EPS_D = 4.0   # eps_d: p 到另一碎片最近点 q 的最大距离 (mm)
EPS_R = 1.0   # eps_r: p 到镜像模板表面最近点 r 的最小距离 (mm)
EPS_T = 1.2   # eps_t: 双向一致性校验阈值 (mm)

# FPFH + RANSAC 是随机采样算法，固定多假设数以保证可复现并降低小碎片误匹配
RANSAC_HYPOTHESES = 4
# 粗配准下采样体素（mm）。骨表面较平滑，1.5mm 在精度/速度间更优
PTC_VOXEL = 2.0
# 精配准估计器：'point2plane' 在平滑骨表面上会沿切向滑移（实测平移误差
# 从 6.0 mm 恶化到 16.0 mm），这里保持点到点。
ICP_ESTIMATOR = 'point2point'
# 对称面估计是否解完整 3D 平面（法向 + 偏移）
FULL_PLANE = True

def face_extract(target, source, model, eps_d=None, eps_r=None, eps_t=None):
    # 提取两个碎片中相近的断面，输出的断面点云按照输入的点云顺序
    # None 时取模块级 EPS_* 常量，便于敏感性分析时统一覆盖
    eps_d = EPS_D if eps_d is None else eps_d
    eps_r = EPS_R if eps_r is None else eps_r
    eps_t = EPS_T if eps_t is None else eps_t
    # d4 > eps_r: 剔除贴在镜像模板外表面上的点，保留断面候选
    fracture1 = display_fracture(source, model, eps_r, False)
    fracture2 = display_fracture(target, model, eps_r, False)
    # d3 < eps_d: 到另一碎片的最近距离足够近
    fracture3 = display_fracture(source, target, eps_d)
    fracture4 = display_fracture(target, source, eps_d)
    # 双向一致性：只保留两边都被判定为断面的点
    face1 = display_fracture(fracture4, fracture2, eps_t)
    face2 = display_fracture(fracture3, fracture1, eps_t)
    return face1, face2

def display_fracture(source, target, dist_thres, inlier=True):
    dists = source.compute_point_cloud_distance(target)
    dists = np.asarray(dists)
    ind = np.where(dists < dist_thres)[0]
    inlier_cloud = source.select_by_index(ind)
    outlier_cloud = source.select_by_index(ind, invert=True)
    if inlier:
        return inlier_cloud
    else:
        return outlier_cloud

def single_ptc(model_poly):    
    polydata = model_poly
    pointsvtk = vtk.vtkPoints()
    pointsvtk.DeepCopy(polydata.GetPoints())
    points = np.zeros((pointsvtk.GetNumberOfPoints(), 3))
    for n in range(pointsvtk.GetNumberOfPoints()):
        k = np.zeros(3)
        pointsvtk.GetPoint(n, k)
        points[n, 0] = k[0]
        points[n, 1] = k[1]
        points[n, 2] = k[2]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd

def get_mc_contour(file, setvalue):
    contour = vtk.vtkDiscreteMarchingCubes()
    contour.SetInputConnection(file.GetOutputPort())
    contour.ComputeNormalsOn()
    contour.SetValue(0, setvalue)
    return contour

def smoothing(smoothing_iterations, pass_band, feature_angle, contour):
    vtk.vtkSmoothPolyDataFilter()
    smoother = vtk.vtkSmoothPolyDataFilter()
    smoother.SetInputConnection(contour.GetOutputPort())
    smoother.SetNumberOfIterations(20)
    smoother.SetRelaxationFactor(0.15)
    smoother.Update()
    return smoother

def stl2ptd_onefile(stl_list):
    ptd_list = []
    pointsvtk = vtk.vtkPoints()
    for i, polydata in enumerate(stl_list):
        points_i = polydata.GetPoints()
        for n in range(points_i.GetNumberOfPoints()):
            k = np.zeros(3)
            points_i.GetPoint(n, k)
            pointsvtk.InsertNextPoint(k[0], k[1], k[2])
    pts = np.zeros((pointsvtk.GetNumberOfPoints(), 3))
    for n in range(pointsvtk.GetNumberOfPoints()):
        pointsvtk.GetPoint(n, pts[n])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    ptd_list.append(pcd)
    return pcd

def stl2ptd_list(stl_list):
    ptclist = []
    for polydata in stl_list:
        pointsvtk = vtk.vtkPoints()
        for n in range(polydata.GetPoints().GetNumberOfPoints()):
            k = np.zeros(3)
            polydata.GetPoints().GetPoint(n, k)
            pointsvtk.InsertNextPoint(k[0], k[1], k[2])
        pts = np.zeros((pointsvtk.GetNumberOfPoints(), 3))
        for n in range(pointsvtk.GetNumberOfPoints()):
            pointsvtk.GetPoint(n, pts[n])
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        ptclist.append(pcd)
    return ptclist

# ============================================================
# P2: 骶骨对称面迭代估计（论文 Section III-C.1）
# ============================================================
def mirror_matrix(normal, offset):
    """关于平面 {x | x·n = offset} 的 4x4 镜像变换"""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = np.eye(3) - 2.0 * np.outer(n, n)
    M[:3, 3] = 2.0 * offset * n
    return M


def plane_from_reflection(A):
    """
    从近似为反射的 4x4 变换中取出对称面 (normal, offset)。

    正确的对称面应满足 M_true = T ∘ M_current，其复合是纯反射；纯反射的
    线性部分特征值为 (1, 1, -1)，-1 对应的特征向量即平面法向。允许法向
    偏离 x 轴，可消除骨盆在 CT 中存在倾斜时固定法向带来的系统性偏差。
    分解不可靠（-1 特征值不够接近）时返回 None。
    """
    R = A[:3, :3]
    t = A[:3, 3]
    w, V = np.linalg.eig(R)
    idx = int(np.argmin(np.abs(w + 1.0)))
    if abs(w[idx] + 1.0) > 0.2:      # 偏离反射太远，退回偏移量更新
        return None
    n = np.real(V[:, idx])
    n = n / max(np.linalg.norm(n), 1e-12)
    if n[0] < 0:                      # 固定朝向，保证平面参数可比较
        n = -n
    d = float(np.dot(n, t) / 2.0)
    return n, d


def trans_sacrum_ptc_iterative(pcd, poly_list=None, max_iter=20, tol=0.5,
                               full_plane=True, verbose=True):
    """
    论文方法：迭代估计骨盆近似对称面 gamma。
    
    Steps:
      1. Create initial random plane gamma^i (normal = CT sagittal plane normal, x-axis)
      2. Mirror sacrum S about this plane -> S^i
      3. ICP-register S^i to original sacrum S^o
      4. Extract new symmetry plane from ICP transformation
      5. Repeat until converged (RMSE change < tol mm)

    full_plane=True 时按 M_true = T ∘ M_current 分解出完整 3D 对称面
    （法向 + 偏移）；否则沿用只更新 x 偏移的原始做法。

    Returns:
        mirror_matrix: final 4x4 mirror matrix
        sym_trans:     final symmetry transformation 4x4 matrix
    """
    # Use STL mesh for better geometry
    if poly_list is not None and len(poly_list) > 0:
        appendfilter = vtk.vtkAppendPolyData()
        for poly in poly_list:
            appendfilter.AddInputData(poly)
        appendfilter.Update()
        cleanfilter = vtk.vtkCleanPolyData()
        cleanfilter.SetInputConnection(appendfilter.GetOutputPort())
        cleanfilter.Update()
        cleaner = cleanfilter.GetOutput()
        
        pointsvtk = cleaner.GetPoints()
        n_pts = pointsvtk.GetNumberOfPoints()
        pts = np.zeros((n_pts, 3))
        for n in range(n_pts):
            pointsvtk.GetPoint(n, pts[n])
        sacrum_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float32)))
    else:
        sacrum_pcd = pcd
    
    # Initial symmetry plane through centroid: x = center_x
    sacrum_points = np.asarray(sacrum_pcd.points).astype(np.float64)
    center_xyz = np.mean(sacrum_points, axis=0)
    current_c = float(center_xyz[0])
    plane_n = np.array([1.0, 0.0, 0.0])
    plane_d = current_c
    prev_rmse = float('inf')
    result_icp = None

    if verbose:
        print(f"  Iterative symmetry estimation (init x={current_c:.2f})...")
    
    for iteration in range(max_iter):
        ma_mirror = mirror_matrix(plane_n, plane_d)
        
        # Clone via constructor (open3d 0.20 compat - no deepcopy method)
        sacrum_mirror = o3d.geometry.PointCloud()
        sacrum_mirror.points = o3d.utility.Vector3dVector(np.asarray(sacrum_pcd.points).copy())
        sacrum_mirror.transform(ma_mirror)
        
        # ICP registration
        threshold = 200.0
        trans_init = np.eye(4, dtype=np.float64)
        
        result_icp = o3d.pipelines.registration.registration_icp(
            sacrum_mirror, sacrum_pcd, threshold, trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint())
        
        rmse = result_icp.inlier_rmse
        
        # Check convergence
        if iteration > 0 and abs(prev_rmse - rmse) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}, RMSE={rmse:.4f} mm")
            break
        
        prev_rmse = rmse
        
        T = np.asarray(result_icp.transformation, dtype=np.float64)
        composed = T @ ma_mirror

        plane = plane_from_reflection(composed) if full_plane else None
        if plane is not None:
            plane_n, plane_d = plane
        else:
            # 原始做法：只更新 x 方向偏移
            orig_centroid_hom = np.append(center_xyz, 1.0)
            transformed_centroid = T @ orig_centroid_hom
            plane_d = float((center_xyz[0] + transformed_centroid[0]) / 2.0)
            plane_n = np.array([1.0, 0.0, 0.0])

    final_ma_mirror = mirror_matrix(plane_n, plane_d)
    if verbose:
        print(f"  Final symmetry plane: n={np.round(plane_n, 3)} d={plane_d:.2f} "
              f"(tilt {np.degrees(np.arccos(min(abs(plane_n[0]), 1.0))):.1f} deg)")

    return final_ma_mirror, result_icp.transformation


def trans_sacrum_ptc(pcd, poly_list):
    """骶骨对称面估计入口 —— 默认使用迭代法"""
    try:
        return trans_sacrum_ptc_iterative(pcd, poly_list, full_plane=FULL_PLANE)
    except Exception as e:
        print(f"  Iterative symmetry failed ({e}), falling back to simple mirror")
        sacrum_points = np.asarray(pcd.points)
        center_x = float(np.mean(sacrum_points[:, 0]))
        
        ma = np.array([[-1, 0, 0, 2 * center_x],
                       [0, 1, 0, 0],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]])
        
        pcdT = copy.deepcopy(pcd)
        pcdT.transform(ma)
        
        threshold = 200.0
        trans_init = np.eye(4)
        
        result_icp = o3d.pipelines.registration.registration_icp(
            pcdT, pcd, threshold, trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint())
        
        return ma, result_icp.transformation


def preprocess_ptc(ptc, voxel_size=None):
    voxel_size = PTC_VOXEL if voxel_size is None else voxel_size
    pcd_down = ptc.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel_size * 2.5, 300))
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(pcd_down, o3d.geometry.KDTreeSearchParamHybrid(voxel_size * 5, 100))
    return pcd_down, pcd_fpfh


def _estimation(use_plane=None):
    """精配准估计器；点到面需要目标点云带法向（preprocess_ptc 已估计）"""
    mode = ICP_ESTIMATOR if use_plane is None else use_plane
    if mode == 'point2plane':
        return o3d.pipelines.registration.TransformationEstimationPointToPlane()
    return o3d.pipelines.registration.TransformationEstimationPointToPoint()

def rigid_regis(source, target, after_list, distance_threshold=10 * 10,
                n_hypotheses=1, seed0=0, init_transforms=None):
    """
    FPFH + RANSAC 粗配准，再用 ICP 精化。

    open3d 的 RANSAC 是随机采样，同一输入多次运行会给出不同结果，对小碎片
    甚至会翻转到镜像或错误朝向（实测同一病例旋转误差可在 23° 与 142° 之间
    跳变）。因此这里默认固定随机种子，并支持：
      - n_hypotheses > 1：多假设取优（按 ICP 后 5mm 内点比例）；
      - init_transforms：额外用给定的初始位姿做一次局部 ICP（小碎片可从
        已归位的大碎片变换出发，利用解剖连续性避免全局误匹配）。
    """
    source_down, source_feature = preprocess_ptc(source)
    target_down, target_feature = preprocess_ptc(target)

    candidates = []
    for h in range(max(1, n_hypotheses)):
        o3d.utility.random.seed(int(seed0) + h)
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down, target_down, source_feature, target_feature,
            mutual_filter=False,
            max_correspondence_distance=distance_threshold,
            estimation_method=o3d.pipelines.registration.
            TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                      o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                          distance_threshold)],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                1000000, 0.999))
        candidates.append(np.asarray(result.transformation))

    for init in (init_transforms or []):
        candidates.append(np.asarray(init))

    best = None
    for init in candidates:
        result_icp = o3d.pipelines.registration.registration_icp(
            source_down, target_down, 50.0, init, _estimation())
        ev = o3d.pipelines.registration.evaluate_registration(
            source_down, target_down, 5.0, result_icp.transformation)
        score = (ev.fitness, -ev.inlier_rmse)
        if best is None or score > best[0]:
            best = (score, result_icp.transformation)

    transform = best[1]
    after_list.append(source_down.transform(transform))
    return transform

def icp_regis(source, target, threshold, use_plane=None):
    mode = ICP_ESTIMATOR if use_plane is None else use_plane
    if mode == 'point2plane' and not target.has_normals():
        target.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(4.0, 30))
    trans_init = np.asarray([[1, 0, 0, 0],
                             [0, 1, 0, 0],
                             [0, 0, 1, 0],
                             [0, 0, 0, 1]])
    result_icp = o3d.pipelines.registration.registration_icp(
        source, target, threshold, trans_init, _estimation(mode))
    return result_icp.transformation

def trans_polydata(polydata: vtk.vtkPolyData, trans):
    # Correct VTK way: vtkTransform + SetMatrix(vtk.vtkMatrix4x4)
    p_transform = vtk.vtkTransform()
    mat = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            mat.SetElement(i, j, float(trans[i][j]))
    p_transform.SetMatrix(mat)
    p_transform_filter = vtk.vtkTransformPolyDataFilter()
    p_transform_filter.SetInputData(polydata)
    p_transform_filter.SetTransform(p_transform)
    p_transform_filter.Update()
    polydata2 = p_transform_filter.GetOutput()
    polydata.DeepCopy(polydata2)

def trans_by_face(k, list, model_sym):
    face_self = o3d.geometry.PointCloud()
    face_0 = o3d.geometry.PointCloud()
    for i in range(0, k):
        frac_face1, frac_face2 = face_extract(list[i], list[k], model_sym)
        face_0.points = o3d.utility.Vector3dVector(np.concatenate((np.asarray(face_0.points),
                                                                   np.asarray(frac_face1.points))))
        face_self.points = o3d.utility.Vector3dVector(np.concatenate((np.asarray(face_self.points),
                                                                      np.asarray(frac_face2.points))))
    icp_ma = icp_regis(face_self, face_0, 5.0)
    return icp_ma

def read_nii(filename):
    reader = vtk.vtkNIFTIImageReader()
    reader.SetFileName(filename)
    reader.Update()
    return reader

def Nii_Reconstruct_all_label(Image_Path, smoothing_iterations, pass_band, feature_angle):
    reader1 = read_nii(Image_Path)
    a, b = reader1.GetOutput().GetScalarRange()
    polylist = []
    for j in range(1, int(b)+1):
        contour = get_mc_contour(reader1, j)
        smoothe = smoothing(smoothing_iterations, pass_band, feature_angle, contour)
        polydata = vtk.vtkPolyData()
        polydata = smoothe.GetOutput()
        polylist.append(polydata)
    return polylist

def pelvis_regis(rebuild_path, right_list_cla, left_list_cla):
    reduction_poly_list = []
    pelvis_polydata_list = Nii_Reconstruct_all_label(rebuild_path, 50, 0.005, 180)
    right_list = []
    left_list = []
    sacrum_list = []
    polylist = []

    for i in range(0, len(right_list_cla)):
        cla = right_list_cla[i] - 1
        right_list.append(pelvis_polydata_list[cla])

    for i in range(0, len(left_list_cla)):
        cla = left_list_cla[i] - 1
        left_list.append(pelvis_polydata_list[cla])

    sacrum_list.append(pelvis_polydata_list[0])

    if len(left_list) <= len(right_list):
        ptclist = stl2ptd_list(right_list)
        polylist = right_list
        model_ptc = stl2ptd_onefile(left_list)
    else:
        ptclist = stl2ptd_list(left_list)
        polylist = left_list
        model_ptc = stl2ptd_onefile(right_list)

    size_order = sorted(range(len(ptclist)),
                        key=lambda i: np.asarray(ptclist[i].points).shape[0],
                        reverse=True)
    ptclist = [ptclist[i] for i in size_order]
    polylist = [polylist[i] for i in size_order]

    sacrum_ptc = stl2ptd_onefile(sacrum_list)
    ma1, trans_ma = trans_sacrum_ptc(sacrum_ptc, sacrum_list)

    ptc_after_list = []
    model_sym = copy.deepcopy(model_ptc)
    model_sym.transform(ma1)
    model_sym.transform(trans_ma)

    tra_matrix = []
    for k in range(0, len(polylist)):
        trans = rigid_regis(ptclist[k], model_sym, ptc_after_list)
        trans_polydata(polylist[k], trans)
        tra = np.asarray(trans)
        tra_matrix.append(tra)

    for k in range(1, len(polylist)):
        icp_ma = trans_by_face(k, ptc_after_list, model_sym)
        ptc_after_list[k] = ptc_after_list[k].transform(icp_ma)
        trans_polydata(polylist[k], icp_ma)
        tra2 = np.asarray(icp_ma)
        tra_matrix[k] = np.matmul(tra_matrix[k], tra2)

    appendfilter = vtk.vtkAppendPolyData()
    for k in range(0, len(polylist)):
        appendfilter.AddInputData(polylist[k])
        appendfilter.Update()
    cleanfilter = vtk.vtkCleanPolyData()
    cleanfilter.SetInputConnection(appendfilter.GetOutputPort())
    cleanfilter.Update()
    reduction_poly_list.append(cleanfilter.GetOutput())

    frac_pcds = []
    for k in range(0, len(ptc_after_list)):
        k_points = []
        for i in range(0, len(ptc_after_list)):
            if i != k:
                _, frac_face2 = face_extract(ptc_after_list[i], ptc_after_list[k], model_sym)
                if np.asarray(frac_face2.points).shape[0] > 0:
                    k_points.append(np.asarray(frac_face2.points))
        face_self = o3d.geometry.PointCloud()
        if len(k_points) > 0:
            face_self.points = o3d.utility.Vector3dVector(np.concatenate(k_points, axis=0))
        frac_pcds.append(face_self)

    appendfilter = vtk.vtkAppendPolyData()
    for k in range(len(reduction_poly_list)):
        appendfilter.AddInputData(reduction_poly_list[k])
        appendfilter.Update()
    cleanfilter = vtk.vtkCleanPolyData()
    cleanfilter.SetInputConnection(appendfilter.GetOutputPort())
    cleanfilter.Update()
    reduction_poly_list.append(cleanfilter.GetOutput())

    return cleanfilter.GetOutput(), polylist, frac_pcds


def pelvis_regis_polylist(frag_dict, template_mode='mirror', face_refine=True,
                          ssm=None, ssm_pc=10, anchor='reference'):
    """
    直接在碎片网格上执行论文 Stage II 复位，返回每个碎片的 4x4 变换。

    与 pelvis_regis 的差别：跳过 Stage I 的标签体素重建，输入是
    {frag_id: vtkPolyData}（frag_id 1-100 骶骨，101-200 左髂，201-300 右髂）。

    Args:
        template_mode: 健侧模板构造方式
            'mirror'   → 论文原始做法，直接镜像健侧
            'ssm'      → 镜像定位 + 群体平均形状（SSM 只做刚体拟合，消融用）
            'hybrid'   → 镜像模板投影到单侧髂骨 SSM 形状空间（mirror + SSM）
            'ssm_main' → 双侧骨折：用患侧主骨块拟合 SSM 合成该侧完整模板
        face_refine: 是否执行断面精配准
        ssm: ssm_hemi.HemiSSM 实例，template_mode 非 'mirror' 时必需
        ssm_pc: SSM 模式使用的主成分个数
        anchor: 'reference' 表示把输出锚定到患侧参考骨块（最大块保持原位，
                与临床"以稳定骨块为基准"及 GT 参考碎片的定义一致）；
                'none' 表示保留与模板对齐后的绝对位姿（论文原始输出）

    Returns:
        transforms: {frag_id: 4x4}，把碎片从骨折位姿映射到复位位姿
        reduced_poly: 合并后的复位骨盆网格
    """
    sacrum, left, right = [], [], []
    for fid, poly in frag_dict.items():
        if 1 <= fid <= 100:
            sacrum.append((fid, poly))
        elif 101 <= fid <= 200:
            left.append((fid, poly))
        elif 201 <= fid <= 300:
            right.append((fid, poly))

    if len(sacrum) == 0 or (len(left) == 0 and len(right) == 0):
        raise ValueError("碎片分组不完整：需要骶骨与至少一侧髂骨")

    # 患侧 = 碎片更多的一侧；健侧作为镜像模板
    if len(left) <= len(right):
        fractured, model = right, left
    else:
        fractured, model = left, right
    if len(model) == 0:
        raise ValueError("健侧没有完整骨块，无法镜像复位")

    fractured.sort(key=lambda t: t[1].GetNumberOfPoints(), reverse=True)
    sacrum_poly_list = [p for _, p in sacrum]

    ptclist = [single_ptc(p) for _, p in fractured]
    sacrum_ptc = stl2ptd_onefile(sacrum_poly_list)

    # 1) 骶骨对称面估计（迭代）
    ma1, trans_ma = trans_sacrum_ptc(sacrum_ptc, sacrum_poly_list)

    if template_mode == 'ssm_main':
        # 双侧骨折：对侧不完整，不能用镜像。以患侧最大主骨块定姿，
        # 由单侧髂骨 SSM 补全缺失的髂骨翼/髋臼部分，合成该侧完整模板。
        if ssm is None:
            raise ValueError("template_mode='ssm_main' 需要传入 ssm 模型")
        main_ptc = ptclist[0]
        fitted = ssm.fit(np.asarray(main_ptc.points), n_pc=ssm_pc)
        model_sym = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.ascontiguousarray(fitted, dtype=np.float64)))
        model_poly_list = []   # 合成模板无需并入输出
    else:
        model_poly_list = [p for _, p in model]
        model_ptc = stl2ptd_onefile(model_poly_list)

        # 2) 健侧镜像模板
        model_sym = copy.deepcopy(model_ptc)
        model_sym.transform(ma1)
        model_sym.transform(trans_ma)

        # 2b) SSM 形状先验：镜像模板已落在患侧位置，再注入单侧髂骨统计形状先验。
        #     模板必须保持稠密（RANSAC 粗配准与断面提取依赖稠密表面点云），
        #     因此把 SSM 实例的位移场平滑叠加回稠密模板，而不是直接替换点云。
        if template_mode in ('ssm', 'hybrid'):
            if ssm is None:
                raise ValueError(f"template_mode='{template_mode}' 需要传入 ssm 模型")
            n_pc = 0 if template_mode == 'ssm' else ssm_pc
            refined = ssm.apply_to_dense(np.asarray(model_sym.points), n_pc=n_pc)
            model_sym.points = o3d.utility.Vector3dVector(
                np.ascontiguousarray(refined, dtype=np.float64))

    # 3) 患侧碎片逐个镜像粗配准（按体积/点数降序）
    #    多假设取优 + 以已归位大碎片的位姿作为局部 ICP 初值，抑制小碎片的
    #    全局误匹配（实测小碎片会翻转到镜像朝向）。
    ptc_after_list = []
    tra_matrix = []
    for k in range(len(fractured)):
        inits = [tra_matrix[k - 1]] if (k >= 1 and tra_matrix) else None
        trans = rigid_regis(ptclist[k], model_sym, ptc_after_list,
                            n_hypotheses=RANSAC_HYPOTHESES, seed0=k,
                            init_transforms=inits)
        trans_polydata(fractured[k][1], trans)
        tra_matrix.append(np.asarray(trans, dtype=np.float64))

    # 4) 断面精配准（从第二块开始，与已归位的碎片断面匹配）
    if face_refine:
        for k in range(1, len(fractured)):
            icp_ma = trans_by_face(k, ptc_after_list, model_sym)
            ptc_after_list[k] = ptc_after_list[k].transform(icp_ma)
            trans_polydata(fractured[k][1], icp_ma)
            tra_matrix[k] = np.matmul(tra_matrix[k], np.asarray(icp_ma, dtype=np.float64))

    transforms = {fractured[k][0]: tra_matrix[k] for k in range(len(fractured))}

    # 5) 输出锚定：临床复位以稳定骨块（最大块）为基准，参考骨块保持原位。
    #    未锚定时整侧会带着约 5 mm 的模板对齐偏移，属可消除的系统误差。
    if anchor == 'reference':
        T_anchor = np.linalg.inv(tra_matrix[0])
        for k, (fid, poly) in enumerate(fractured):
            transforms[fid] = T_anchor @ tra_matrix[k]
            trans_polydata(poly, T_anchor)

    appendfilter = vtk.vtkAppendPolyData()
    for _, poly in fractured:
        appendfilter.AddInputData(poly)
    for _, poly in model:
        appendfilter.AddInputData(poly)
    appendfilter.Update()
    cleanfilter = vtk.vtkCleanPolyData()
    cleanfilter.SetInputConnection(appendfilter.GetOutputPort())
    cleanfilter.Update()
    return transforms, cleanfilter.GetOutput()
