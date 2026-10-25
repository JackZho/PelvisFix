# coding = utf-8
"""
Stage I 碎片标记评测（PENGWIN Task1 的碎片级 GT）。

指标（对齐"学习式碎片分割 + 几何后处理"路线的实验设计）：
  - 碎片级 Dice：预测实例与 GT 实例做最优二分匹配（Hungarian，按 Dice），
    取每个 GT 碎片匹配后的 Dice；未匹配记为 0；
  - 碎片数误差：|n_pred - n_gt|；
  - 小碎片召回：GT 体积 < small_mm3 的碎片中被正确匹配（Dice > 0.5）的比例；
  - 接触骨块分离率：多块 GT 被同一预测实例吞并的比例（1 - 分离率）。
  - 表面距离 ASSD 与 HD95 需网格化，这里只统计体素级指标，必要时再补。

预测与 GT 的标签编号互不相同，全部按体素重叠匹配，不依赖任何 ID 约定。

用法：
    python evaluate_stage1.py --pred-dir output/stage1_geo --cases 001 002 --output-csv ...
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import SimpleITK as sitk
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '01_FractureCT', 'PENGWIN_Task1', 'labels')


def instance_map_from_gt(label_arr):
    ids = [int(v) for v in np.unique(label_arr) if v > 0]
    return {i: label_arr == i for i in ids}


def instance_map_from_pred(label_arr):
    ids = [int(v) for v in np.unique(label_arr) if v > 0]
    return {i: label_arr == i for i in ids}


def dice(a, b):
    na = int(a.sum())
    nb = int(b.sum())
    if na + nb == 0:
        return 0.0
    return 2.0 * int((a & b).sum()) / (na + nb)


def evaluate_case(gt_arr, pred_arr, spacing, small_mm3=8000.0, dice_thresh=0.5):
    gt = instance_map_from_gt(gt_arr)
    pred = instance_map_from_pred(pred_arr)
    vox_mm3 = float(np.prod(spacing))
    gt_ids = sorted(gt)
    pred_ids = sorted(pred)

    if not gt_ids:
        return None

    D = np.zeros((len(gt_ids), len(pred_ids)))
    overlap = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    for i, gi in enumerate(gt_ids):
        g = gt[gi]
        for j, pj in enumerate(pred_ids):
            p = pred[pj]
            inter = int((g & p).sum())
            overlap[i, j] = inter
            na, nb = int(g.sum()), int(p.sum())
            D[i, j] = 2.0 * inter / max(na + nb, 1)

    matched = np.zeros(len(gt_ids), dtype=bool)
    frag_dice = np.zeros(len(gt_ids))
    if len(pred_ids) > 0:
        rows, cols = linear_sum_assignment(-D)
        for r, c in zip(rows, cols):
            if D[r, c] > 0:
                frag_dice[r] = D[r, c]
                matched[r] = D[r, c] > 0

    # 接触骨块分离：同一预测实例覆盖了 >=2 个 GT 破碎片（各占该预测实例 >=5% 体素）
    merged = 0
    for j, pj in enumerate(pred_ids):
        col = overlap[:, j]
        np_vox = max(int(pred[pj].sum()), 1)
        sharing = int(np.sum(col >= 0.05 * np_vox))
        if sharing >= 2:
            merged += sharing

    small = [i for i, gi in enumerate(gt_ids) if gt[gi].sum() * vox_mm3 < small_mm3]
    small_hit = sum(1 for i in small if frag_dice[i] > dice_thresh)

    return {
        'n_gt': len(gt_ids),
        'n_pred': len(pred_ids),
        'n_matched': int((frag_dice > dice_thresh).sum()),
        'dice_mean': float(frag_dice.mean()),
        'dice_median': float(np.median(frag_dice)),
        'dice_min': float(frag_dice.min()),
        'n_gt_small': len(small),
        'small_recall': (float(small_hit) / len(small)) if small else 1.0,
        'merged_pairs': merged,
        'n_gt_total': len(gt_ids),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True,
                    help='预测标签目录：<case>.nii.gz / .mha / .npy（与 GT 同一网格）')
    ap.add_argument('--gt-root', default=GT_ROOT)
    ap.add_argument('--cases', nargs='+', default=['all'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--small-mm3', type=float, default=8000.0)
    ap.add_argument('--output-csv', default='output/stage1_eval.csv')
    args = ap.parse_args()

    def find_pred(cid):
        for ext in ('.nii.gz', '.mha', '.nrrd', '.npy'):
            p = os.path.join(args.pred_dir, cid + ext)
            if os.path.exists(p):
                return p
        return None

    gt_files = sorted(glob.glob(os.path.join(args.gt_root, '*.mha')))
    cases = [os.path.basename(p)[:-4] for p in gt_files]
    if args.cases != ['all']:
        cases = [c for c in args.cases if c in cases]
    if args.limit:
        cases = cases[:args.limit]

    rows = []
    for cid in cases:
        pred_path = find_pred(cid)
        if pred_path is None:
            print(f'{cid}: no prediction')
            continue
        gt_img = sitk.ReadImage(os.path.join(args.gt_root, f'{cid}.mha'))
        if pred_path.endswith('.npy'):
            pred_arr = np.load(pred_path)
        else:
            pred_arr = sitk.GetArrayFromImage(sitk.ReadImage(pred_path))
        gt_arr = sitk.GetArrayFromImage(gt_img)

        r = evaluate_case(gt_arr, pred_arr, gt_img.GetSpacing(), small_mm3=args.small_mm3)
        if r is None:
            continue
        r['case_id'] = cid
        rows.append(r)
        print(f'{cid}: GT {r["n_gt"]} pred {r["n_pred"]} matched {r["n_matched"]} '
              f'Dice {r["dice_mean"]:.3f} small_recall {r["small_recall"]:.2f} '
              f'merged {r["merged_pairs"]}', flush=True)

    if rows:
        keys = ['dice_mean', 'dice_median', 'n_gt', 'n_pred', 'n_matched',
                'small_recall', 'merged_pairs']
        print(f'\n=== Stage I fragment evaluation ({len(rows)} cases) ===')
        for k in keys:
            vals = np.array([r[k] for r in rows], dtype=float)
            print(f'{k:<14} mean {vals.mean():.3f} ± {vals.std():.3f}')
        n_err = np.array([abs(r['n_pred'] - r['n_gt']) for r in rows], dtype=float)
        print(f'{"count_err":<14} mean {n_err.mean():.2f} ± {n_err.std():.2f}')

        os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
        fields = ['case_id', 'n_gt', 'n_pred', 'n_matched', 'dice_mean',
                  'dice_median', 'dice_min', 'n_gt_small', 'small_recall',
                  'merged_pairs']
        with open(args.output_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([{k: r[k] for k in fields} for r in rows])
        print(f'saved: {args.output_csv}')


if __name__ == '__main__':
    main()
