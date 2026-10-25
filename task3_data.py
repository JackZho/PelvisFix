# coding = utf-8
"""
PENGWIN 2026 Task 3 临床骨折数据读取工具。

数据目录：
    04_ReductionGT/PENGWIN26_task3_clinical_fractures_train/mesh/<case_id>/
        peripelvic-fracture-fragments.obj   多碎片骨盆网格（o 名即碎片 ID）
        plan_pl_gt.json                     GT 复位刚体变换

碎片 ID 范围：1-100 骶骨，101-200 左侧髂骨，201-300 右侧髂骨。
"""
import json
import os

import numpy as np

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '04_ReductionGT', 'PENGWIN26_task3_clinical_fractures_train', 'mesh')


def case_ids(root=DATA_ROOT):
    """返回按数字排序的病例 ID 列表"""
    if not os.path.isdir(root):
        return []
    ids = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    return sorted(ids, key=lambda s: int(s) if s.isdigit() else 0)


def bone_of(frag_id):
    """碎片 ID -> 'SA' / 'LI' / 'RI'"""
    if 1 <= frag_id <= 100:
        return 'SA'
    if 101 <= frag_id <= 200:
        return 'LI'
    if 201 <= frag_id <= 300:
        return 'RI'
    return None


def load_obj_objects(obj_path):
    """
    解析 OBJ 的 `o <id>` 分块，返回 {int_id: (vertices, faces)}。

    不依赖 trimesh 的 split_object —— 该选项会按连通性把同一碎片再切成
    `1`、`1_1`、`1_2` 等，导致碎片 ID 与 GT 的 fragment_id 无法对应。
    """
    verts_all = []
    objects = {}
    cur_id = None
    cur_faces = []

    with open(obj_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                verts_all.append([float(x) for x in line[2:].split()[:3]])
            elif line.startswith('o '):
                if cur_id is not None and cur_faces:
                    objects[cur_id] = np.array(cur_faces, dtype=np.int64)
                cur_id = int(line[2:].strip())
                cur_faces = []
            elif line.startswith('f '):
                idx = [int(tok.split('/')[0]) - 1 for tok in line[2:].split()]
                for k in range(1, len(idx) - 1):
                    cur_faces.append([idx[0], idx[k], idx[k + 1]])
    if cur_id is not None and cur_faces:
        objects[cur_id] = np.array(cur_faces, dtype=np.int64)

    verts_all = np.asarray(verts_all, dtype=np.float64)
    out = {}
    for k, f in objects.items():
        used = np.unique(f)
        remap = -np.ones(verts_all.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.shape[0])
        out[k] = (verts_all[used], remap[f])
    return out


def load_gt(json_path):
    """读取 GT 复位矩阵，返回 {int_id: 4x4}"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    gt = {}
    for item in data:
        gt[int(item['fragment_id'])] = np.asarray(item['transformation'], dtype=np.float64)
    return gt


def load_case(case_id, root=DATA_ROOT):
    """读取单个病例：返回 ({frag_id: (verts, faces)}, gt_dict)"""
    case_dir = os.path.join(root, str(case_id))
    obj = load_obj_objects(os.path.join(case_dir, 'peripelvic-fracture-fragments.obj'))
    gt = load_gt(os.path.join(case_dir, 'plan_pl_gt.json'))
    return obj, gt


def trimesh_from_arrays(verts, faces):
    """(verts, faces) -> trimesh.Trimesh（延迟导入，避免无关依赖）"""
    import trimesh
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def vtk_polydata_from_arrays(verts, faces):
    """(verts, faces) -> vtk.vtkPolyData"""
    import vtk
    from vtk.util import numpy_support
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(verts), deep=True))
    faces = np.asarray(faces, dtype=np.int64)
    tri_cells = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(faces.shape[0], numpy_support.numpy_to_vtkIdTypeArray(tri_cells, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_points)
    poly.SetPolys(cells)
    return poly


def rotation_angle_deg(R_pred, R_gt):
    """两个旋转矩阵之间的夹角（度）"""
    R = np.asarray(R_pred)[:3, :3].T @ np.asarray(R_gt)[:3, :3]
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def translation_error_mm(T_pred, T_gt, centroid=None):
    """
    碎片平移误差（mm）。

    刚体变换的平移分量 t 依赖旋转中心/坐标系原点，若骨盆坐标原点离碎片很远，
    直接比较 t 会放大小角度旋转的影响（原点距碎片 1 m 时 5° 就产生 ~87 mm）。
    因此默认比较碎片质心在两种变换后的位置差：
        || (R_pred c + t_pred) - (R_gt c + t_gt) ||
    未给 centroid 时退化为比较 t。
    """
    T_pred = np.asarray(T_pred)
    T_gt = np.asarray(T_gt)
    if centroid is None:
        return float(np.linalg.norm(T_pred[:3, 3] - T_gt[:3, 3]))
    c = np.asarray(centroid, dtype=np.float64)
    p_pred = T_pred[:3, :3] @ c + T_pred[:3, 3]
    p_gt = T_gt[:3, :3] @ c + T_gt[:3, 3]
    return float(np.linalg.norm(p_pred - p_gt))
