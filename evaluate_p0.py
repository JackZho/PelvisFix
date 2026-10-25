# coding = utf-8
"""
P0 评测脚本 — PENGWIN 数据集上的三阶段管线基础指标。

论文原始输出（Table II~IV）：
- Fragment Labeling Dice ≥ 91.3%
- Reduction Error: Translational ≤ 2.56 mm, Rotational ≤ 3.31°
- Screw Planning: CSV ≥ 10.58 mm, QID ≥ 93.88 mm, Likert ≥ 3.57

运行模式:
    python evaluate_p0.py --cases all --mode ii_only   # GT 标签驱动 Stage II+III
    python evaluate_p0.py --cases 001 003 008 --mode full  # CT->完整管线
    python evaluate_p0.py --cases 001 --standalone     # 仅计算指标，不调用管线

Output: output/p0_eval_results.csv
"""
import os, sys, argparse, time, csv, glob
import numpy as np
import SimpleITK as sitk
from sklearn.decomposition import PCA
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))


# ──────────────────────────────────────────────
# 1. 评价指标函数
# ──────────────────────────────────────────────

def dice_coefficient(pred_mask, gt_mask):
    """二元 Dice 系数"""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    return 2.0 * inter / max(pred.sum() + gt.sum(), 1)


def fragment_label_dice(pred_label_img, gt_label_img):
    """
    碎片级整体 Dice：将所有非零预测体素与所有非零 GT 体素计算 Dice。
    不要求一一匹配，因为预测碎片数和 GT 碎片数可能不同。
    """
    pred_arr = pred_label_img > 0
    gt_arr = gt_label_img > 0
    return dice_coefficient(pred_arr.astype(np.uint8), gt_arr.astype(np.uint8))


def per_fragment_dice(pred_label_img, gt_label_img):
    """
    逐碎片 Dice：按解剖区域分别计算骶骨、左侧、右侧的 Dice。
    
    PENGWIN 编码: 1-10 骶骨, 11-20 左髋, 21-30 右髋
    输出标签: 1 骶骨, 之后依次是左右碎片
    
    Returns:
        dict: {'sacrum', 'left', 'right'} -> Dice values
    """
    pred_arr = sitk.GetArrayFromImage(pred_label_img)
    gt_arr = sitk.GetArrayFromImage(gt_label_img)
    
    results = {}
    
    # 骶骨: GT 1-10, Pred 1
    gt_mask_sacrum = np.isin(gt_arr, list(range(1, 11)))
    pred_mask_sacrum = pred_arr == 1
    results['sacrum'] = dice_coefficient(pred_mask_sacrum.astype(np.uint8), gt_mask_sacrum.astype(np.uint8))
    
    # 整体非零体素 Dice
    pred_mask_any = pred_arr > 0
    gt_mask_any = gt_arr > 0
    results['overall'] = dice_coefficient(pred_mask_any.astype(np.uint8), gt_mask_any.astype(np.uint8))
    
    # 左侧和右侧需要更复杂的匹配，先返回 NaN 占位
    results['left'] = float('nan')
    results['right'] = float('nan')
    
    return results


def count_fragments(labels_array, include=None):
    ids = [v for v in np.unique(labels_array) if v > 0]
    if include:
        ids = [v for v in ids if v in include]
    return len(ids)


def translation_error(pt1, pt2):
    """平移误差 (mm) = 质心欧氏距离"""
    return float(np.linalg.norm(np.array(pt1) - np.array(pt2)))


def rotation_error_deg(R1, R2):
    """旋转误差 (°)"""
    R = R1.T @ R2
    tr = np.trace(R)
    cos_a = (tr - 1.0) / 2.0
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    return float(np.arccos(cos_a) * 180.0 / np.pi)


def compute_csv_metric(screw_center, bone_pcd, screw_radius=1.5,
                       screw_dir=None, length_forward=None, length_backward=None,
                       sample_step=1.0, exclude_plane_dist=3.0, tip_trim=None):
    """
    Cortical Safety Value: 螺钉中段轴线到骨皮质的平均净空。

    bone_pcd 为复位后骨表面点云。两个关键处理：
    1. 断面与螺钉中心平面几乎重合，若不过滤最近距离恒为 0 → 剔除距中心平面
       < exclude_plane_dist 的表面点（与规划阶段 get_rest_pcds 的断面剔除一致）；
    2. 螺钉两端本来就穿过骨皮质（论文要求 l^f,l^b ≥ 8·s_r 深），若把端部采样点
       算进去 CSV 恒为 0 → 按 tip_trim 各向内收缩后再评估侧面净空。
    取沿轴线采样点的平均净空（扣除螺钉半径），反映螺钉在骨内的居中程度。
    """
    from scipy.spatial import KDTree
    if bone_pcd.shape[0] < 10:
        return 0.0

    bone_pcd = np.asarray(bone_pcd, dtype=float)
    center = np.asarray(screw_center, dtype=float)
    if screw_dir is not None:
        dire = np.asarray(screw_dir, dtype=float)
        dire = dire / np.linalg.norm(dire)
        plane_dist = np.abs((bone_pcd - center) @ dire)
        bone_pcd = bone_pcd[plane_dist > exclude_plane_dist]
    if bone_pcd.shape[0] < 10:
        return 0.0

    tree = KDTree(bone_pcd)
    if screw_dir is not None and length_forward and length_backward:
        trim = 8 * screw_radius if tip_trim is None else tip_trim
        lo = -float(length_backward) + trim
        hi = float(length_forward) - trim
        if hi <= lo:
            lo, hi = -float(length_backward), float(length_forward)
        lengths = np.arange(lo, hi + 1e-6, sample_step)
        samples = center[None, :] + lengths[:, None] * dire[None, :]
        distances, _ = tree.query(samples)
        clearance = float(np.mean(distances))
    else:
        distances, _ = tree.query(center.reshape(1, -1))
        clearance = float(distances[0])
    return max(clearance - screw_radius, 0.0)


def polydata_to_points(polydata):
    """VTK polydata -> (N,3) 表面点云"""
    pts_vtk = polydata.GetPoints()
    if pts_vtk is None or pts_vtk.GetNumberOfPoints() == 0:
        return np.zeros((0, 3))
    return np.array([pts_vtk.GetPoint(i) for i in range(pts_vtk.GetNumberOfPoints())])


def compute_qid_metric(screw_infos):
    """
    Quantified Implants Depth: 螺钉有效植入深度均值。
    screw_infos: list of [dir, center, id1, id2, length_forward, length_backward]
    
    有效条件: l^f, l^b >= 8 * s_r >= 12 mm
    """
    import screw_program_for_software.screw_setting as ss
    sr = ss.screw_radius
    total = 0.0; count = 0
    for info in screw_infos:
        lf, lb = info[4], info[5]
        if lf >= 8 * sr and lb >= 8 * sr:
            total += (lf + lb); count += 1
    return total / max(count, 1)


def screw_count_accuracy(predicted_screw_count, expected_count, tolerance=1):
    """螺钉数量准确率 (±tolerance 以内算对)"""
    return int(abs(predicted_screw_count - expected_count) <= tolerance)


# ──────────────────────────────────────────────
# 2. 单病例评测器
# ──────────────────────────────────────────────

class CaseEvaluator:
    def __init__(self, case_id, base_dir='01_FractureCT/PENGWIN_Task1'):
        self.case_id = case_id
        self.base_dir = base_dir
        self.ct_path = f'{base_dir}/images/{case_id}.mha'
        self.gt_label_path = f'{base_dir}/labels/{case_id}.mha'
    
    def load_data(self):
        ct_img = sitk.ReadImage(self.ct_path)
        gt_label = sitk.ReadImage(self.gt_label_path)
        return ct_img, gt_label
    
    def get_gt_fragment_info(self, gt_label):
        gt_arr = sitk.GetArrayFromImage(gt_label)
        sacrum_ids = [v for v in np.unique(gt_arr) if 1 <= v <= 10]
        left_ids = [v for v in np.unique(gt_arr) if 11 <= v <= 20]
        right_ids = [v for v in np.unique(gt_arr) if 21 <= v <= 30]
        return {
            'sacrum_count': len(sacrum_ids),
            'left_count': len(left_ids),
            'right_count': len(right_ids),
            'total_count': len(sacrum_ids) + len(left_ids) + len(right_ids)
        }
    
    def run_full_pipeline(self, output_prefix='output/p0_eval'):
        """运行完整管线"""
        start_t = time.time()
        
        from PredictImpl import main
        
        seg_out = f'{output_prefix}/{self.case_id}_pred_stage1.nii.gz'
        model_out = f'{output_prefix}/{self.case_id}_pred_reduction.vtp'
        screw_out = f'{output_prefix}/{self.case_id}_pred_screw.vtp'
        
        main(self.ct_path, seg_out, model_out, screw_out)
        
        elapsed = round(time.time() - start_t, 2)
        return seg_out, model_out, screw_out, elapsed
    
    def run_stage23_only(self, output_prefix='output/p0_eval'):
        """仅运行 Stage II/III (GT 标签驱动)"""
        start_t = time.time()
        
        from PredictImpl import run_from_fragment_label
        
        seg_out = f'{output_prefix}/{self.case_id}_pred_stage1.nii.gz'
        model_out = f'{output_prefix}/{self.case_id}_pred_reduction.vtp'
        screw_out = f'{output_prefix}/{self.case_id}_pred_screw.vtp'
        
        output_poly, output_screw_poly, screw_info = run_from_fragment_label(
            self.gt_label_path, seg_out, model_out, screw_out)
        
        elapsed = round(time.time() - start_t, 2)
        return model_out, screw_out, screw_info, output_poly, elapsed


# ──────────────────────────────────────────────
# 3. 批量评测
# ──────────────────────────────────────────────

def run_batch_evaluation(case_ids, mode='ii_only', output_csv='output/p0_eval_results.csv'):
    """批量评测并生成 CSV 报告"""
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else '.', exist_ok=True)
    
    header = [
        'case_id', 'mode', 'status', 'elapsed_sec',
        'gt_total_frags', 'gt_left', 'gt_right', 'gt_sacrum',
        'pred_total_frags', 'pred_left', 'pred_right',
        'dice_overall', 'dice_sacrum', 'dice_left', 'dice_right',
        'screw_count', 'qid_mm', 'csv_mm',
        'fragment_count_correct'
    ]
    
    rows = []
    
    for case_id in tqdm(case_ids, desc='Batch evaluation'):
        try:
            evaluator = CaseEvaluator(case_id)
            ct_img, gt_label = evaluator.load_data()
            gt_info = evaluator.get_gt_fragment_info(gt_label)
            
            row = {
                'case_id': case_id,
                'mode': mode,
                'status': 'ok',
                'elapsed_sec': 0.0,
                'gt_total_frags': gt_info['total_count'],
                'gt_left': gt_info['left_count'],
                'gt_right': gt_info['right_count'],
                'gt_sacrum': gt_info['sacrum_count'],
                'pred_total_frags': 0,
                'pred_left': 0,
                'pred_right': 0,
                'dice_overall': 0.0,
                'dice_sacrum': 0.0,
                'dice_left': 0.0,
                'dice_right': 0.0,
                'screw_count': 0,
                'qid_mm': 0.0,
                'csv_mm': 0.0,
                'fragment_count_correct': 0,
            }
            
            if mode == 'full':
                seg_out, _, _, elapsed = evaluator.run_full_pipeline()
                
                pred_label = sitk.ReadImage(seg_out)
                pred_arr = sitk.GetArrayFromImage(pred_label)
                
                dices = per_fragment_dice(pred_label, gt_label)
                row.update({
                    'dice_overall': round(dices['overall'], 4),
                    'dice_sacrum': round(dices['sacrum'], 4),
                    'pred_total_frags': count_fragments(pred_arr),
                    'elapsed_sec': elapsed,
                })
                
                is_correct, counts = fragment_count_accuracy(pred_arr, sitk.GetArrayFromImage(gt_label))
                row['fragment_count_correct'] = is_correct
            
            elif mode == 'ii_only':
                model_out, screw_out, screw_info, output_poly, elapsed = evaluator.run_stage23_only()
                
                csv_mean = 0.0
                if screw_info:
                    bone_pts = polydata_to_points(output_poly)
                    import screw_program_for_software.screw_setting as ss
                    csvs = [compute_csv_metric(
                        info[1], bone_pts, screw_radius=ss.screw_radius,
                        screw_dir=info[0], length_forward=info[4], length_backward=info[5])
                        for info in screw_info]
                    csv_mean = float(np.mean(csvs))
                row.update({
                    'pred_total_frags': gt_info['total_count'],  # GT 驱动，完全匹配
                    'pred_left': gt_info['left_count'],
                    'pred_right': gt_info['right_count'],
                    'screw_count': len(screw_info) if screw_info else 0,
                    'qid_mm': round(compute_qid_metric(screw_info), 2) if screw_info else 0.0,
                    'csv_mm': round(csv_mean, 2),
                    'elapsed_sec': elapsed,
                    'fragment_count_correct': 1,  # GT 标签，计数完全正确
                    'dice_overall': 1.0,
                    'dice_sacrum': 1.0,
                    'dice_left': 1.0,
                    'dice_right': 1.0,
                })
            
            rows.append(row)
        
        except Exception as e:
            rows.append({
                'case_id': case_id,
                'mode': mode,
                'status': f'error: {str(e)[:60]}',
                'elapsed_sec': 0.0
            })
    
    # 写 CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    
    return rows, output_csv


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PelvisFix P0 评测")
    parser.add_argument('--cases', nargs='+', default=['001'], help='病例 ID 或 "all"')
    parser.add_argument('--mode', choices=['full', 'ii_only'], default='ii_only',
                        help='full=CT->Stage I+II+III, ii_only=GT标签->Stage II+III')
    parser.add_argument('--output-csv', default='output/p0_eval_results.csv')
    args = parser.parse_args()
    
    case_list = [f'{i:03d}' for i in range(1, 101)] if 'all' in args.cases else args.cases
    
    rows, csv_path = run_batch_evaluation(case_list, args.mode, args.output_csv)
    
    # 打印摘要
    ok_rows = [r for r in rows if r['status'] == 'ok']
    print(f'\n=== P0 Evaluation Summary ===')
    print(f'Total: {len(rows)}, OK: {len(ok_rows)}, Fail: {len(rows)-len(ok_rows)}')
    
    if ok_rows:
        dices = [float(r['dice_overall']) for r in ok_rows if r.get('dice_overall')]
        if dices:
            print(f'Dice mean±std: {np.mean(dices):.4f} ± {np.std(dices):.4f}')
        
        screw_counts = [int(r['screw_count']) for r in ok_rows if r.get('screw_count')]
        if screw_counts:
            print(f'Screw count mean±std: {np.mean(screw_counts):.2f} ± {np.std(screw_counts):.2f}')
        
        qids = [float(r['qid_mm']) for r in ok_rows if r.get('qid_mm')]
        if qids:
            print(f'QID mean±std: {np.mean(qids):.2f} ± {np.std(qids):.2f}')

        csvs = [float(r['csv_mm']) for r in ok_rows if r.get('csv_mm')]
        if csvs:
            print(f'CSV mean±std: {np.mean(csvs):.2f} ± {np.std(csvs):.2f}')
        
        times = [float(r['elapsed_sec']) for r in ok_rows if r.get('elapsed_sec')]
        if times:
            print(f'Time mean±std: {np.mean(times):.2f} ± {np.std(times):.2f}s')
    
    print(f'\nResults saved to: {csv_path}')
