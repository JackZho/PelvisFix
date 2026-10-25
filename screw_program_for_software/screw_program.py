# coding = utf-8
import numpy as np
import screw_program_for_software.data_preprocess_software as data_preprocess_software
import screw_program_for_software.core_software as core_software
import screw_program_for_software.screw_setting as screw_setting
import vtk
import open3d as o3d


def vtk_to_pcd(polydata_list):
    pcd_list = []
    pointsvtk = vtk.vtkPoints()
    for polydata in polydata_list:
        pointsvtk.DeepCopy(polydata.GetPoints())

        points = np.zeros((pointsvtk.GetNumberOfPoints(), 3))
        for n in range(pointsvtk.GetNumberOfPoints()):
            k_p = np.zeros(3)
            pointsvtk.GetPoint(n, k_p)
            points[n, 0] = k_p[0]
            points[n, 1] = k_p[1]
            points[n, 2] = k_p[2]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd_list.append(pcd)

    return pcd_list


def rotation_matrix_from_y_axis(dire):
    """返回把 vtk 圆柱默认的 Y 轴旋转到 dire 的 3x3 旋转矩阵"""
    dire = np.asarray(dire, dtype=float)
    dire = dire / np.linalg.norm(dire)
    y_axis = np.array([0.0, 1.0, 0.0])
    v = np.cross(y_axis, dire)
    s = np.linalg.norm(v)
    c = float(np.dot(y_axis, dire))
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        # 反向，绕 X 轴转 180 度
        return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    vx = np.array([[0.0, -v[2], v[1]],
                   [v[2], 0.0, -v[0]],
                   [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx.dot(vx) * ((1.0 - c) / (s ** 2))


def create_screw_cylinder(center, dire, length_forward, length_backward):
    """按螺钉规划结果生成圆柱 polydata：中心点 center，方向 dire，前后长度"""
    radius = screw_setting.screw_radius
    height = float(length_forward + length_backward)
    if height <= 0:
        return None

    cylinder = vtk.vtkCylinderSource()
    cylinder.SetRadius(radius)
    cylinder.SetHeight(height)
    cylinder.SetResolution(24)
    cylinder.SetCapping(True)
    cylinder.Update()

    rot = rotation_matrix_from_y_axis(dire)
    # 圆柱默认沿 Y 轴、以原点为中心；先旋转到目标方向，再平移到螺钉中点
    mid = np.asarray(center, dtype=float) + np.asarray(dire, dtype=float) / np.linalg.norm(dire) \
        * ((length_forward - length_backward) / 2.0)

    matrix = vtk.vtkMatrix4x4()
    for i in range(3):
        for j in range(3):
            matrix.SetElement(i, j, rot[i, j])
        matrix.SetElement(i, 3, mid[i])
    matrix.SetElement(3, 3, 1.0)

    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix)

    transform_filter = vtk.vtkTransformPolyDataFilter()
    transform_filter.SetInputConnection(cylinder.GetOutputPort())
    transform_filter.SetTransform(transform)
    transform_filter.Update()
    return transform_filter.GetOutput()


def screw_info_to_polydata(path_info):
    """将 [dir, center, id1, id2, length_forward, length_backward] 列表转成 polydata"""
    screw_polys = []
    for info in path_info:
        poly = create_screw_cylinder(info[1], info[0], info[4], info[5])
        if poly is not None:
            screw_polys.append(poly)
    if len(screw_polys) == 0:
        return None
    append_filter = vtk.vtkAppendPolyData()
    for poly in screw_polys:
        append_filter.AddInputData(poly)
    append_filter.Update()
    return append_filter.GetOutput()


def screw_program(stls, frac_pcds, return_info=False):
    """
    Stage III：基于复位后的骨块与骨折面点云规划螺钉。

    Args:
        stls: 复位后各骨块的 vtkPolyData 列表
        frac_pcds: 每个骨块参与配准的断面点云（open3d PointCloud 列表）
    Returns:
        螺钉圆柱合并后的 vtkPolyData；若 return_info=True 则同时返回规划参数列表
    """
    if frac_pcds is None or len(frac_pcds) == 0:
        return (None, []) if return_info else None

    all_pcds = vtk_to_pcd(stls)

    # 骨折面附近的点从“可植入区域”中剔除，只保留远离断面的骨内点
    rest_pcds = data_preprocess_software.get_rest_pcds(all_pcds, frac_pcds)
    rest_pcds = data_preprocess_software.downSample(rest_pcds)
    rest_pcds_for_explore = data_preprocess_software.downSample(
        rest_pcds, voxel_size=screw_setting.voxel_size * 2)

    # 初始规划：DBSCAN 聚类骨折面 + PCA 数量估计 + 近似 Chebyshev 中心定位
    path_info, fallback_info = core_software.initial_program(frac_pcds, all_pcds, rest_pcds)

    # 方向/深度优化：锥形候选方向搜索 + 干涉检查
    rf_path_info = core_software.get_optimal_info(path_info, rest_pcds, rest_pcds_for_explore)
    # 回退：对未找到可行螺钉的中心，改用骨局部主轴重新搜索
    if fallback_info:
        rf_path_info = core_software.get_optimal_info(
            fallback_info, rest_pcds, rest_pcds_for_explore, init_info=rf_path_info)

    screw_poly = screw_info_to_polydata(rf_path_info)
    if return_info:
        return screw_poly, rf_path_info
    return screw_poly
