# coding = utf-8
"""
把 nnU-Net 的 14 类碎片预测转换成论文管线可用的 PENGWIN 编码标签，
然后直接驱动 Stage II/III（复位 + 螺钉规划），验证"学习式 Stage I + 几何 Stage II/III"
是否能端到端跑通。

类别语义（prepare_task1_nnunet.py）：
    class 1     骶骨主体        class 2-4   骶骨碎块
    class 5     髂骨 A 主体     class 6-10  髂骨 A 碎块
    class 11    髂骨 B 主体     class 12-14 髂骨 B 碎块

PENGWIN 编码：1-10 骶骨、11-20 左侧、21-30 右侧。左右按两组髂骨的平均 x 判定
（x 较大者记为左侧），Stage II 会按碎片数量自行决定患侧，所以这里只需保持两组不混淆。

用法：
    python run_stage1_to_stage2.py --pred-dir output/stage1_nnunet_post \
        --limit 20 --out-dir D:/TMP/e2e
"""
import argparse
import glob
import os
import sys
import time
import traceback

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PredictImpl import adapt_fragment_label
from Reduction_methods import pelvis_regis

SACRUM = {1, 2, 3, 4}
ILIUM_A = {5, 6, 7, 8, 9, 10}
ILIUM_B = {11, 12, 13, 14}


def to_pengwin_label(pred_path, out_path):
    """14 类 → PENGWIN 编码；返回 (类别映射, 骨骶骨块数, 两组髂骨块数)"""
    img = sitk.ReadImage(pred_path)
    arr = sitk.GetArrayFromImage(img).astype(np.int32)

    def mean_x(classes):
        mask = np.isin(arr, list(classes))
        if not mask.any():
            return None, 0
        return float(np.nonzero(mask)[2].mean()), len(
            [c for c in classes if (arr == c).any()])

    xa, na = mean_x(ILIUM_A)
    xb, nb = mean_x(ILIUM_B)
    a_is_left = (xb is None) or (xa is not None and xa > xb)

    mapping = {}
    for c in sorted(SACRUM):
        if (arr == c).any():
            mapping[c] = c
    next_left, next_right = 11, 21
    for c in sorted(ILIUM_A):
        if (arr == c).any():
            mapping[c] = next_left if a_is_left else next_right
            if a_is_left:
                next_left += 1
            else:
                next_right += 1
    for c in sorted(ILIUM_B):
        if (arr == c).any():
            mapping[c] = next_left if not a_is_left else next_right
            if not a_is_left:
                next_left += 1
            else:
                next_right += 1

    out = np.zeros_like(arr)
    for old, new in mapping.items():
        out[arr == old] = new
    result = sitk.GetImageFromArray(out.astype(np.uint8))
    result.CopyInformation(img)
    sitk.WriteImage(result, out_path, useCompression=True)

    n_sacrum = len([c for c in SACRUM if (arr == c).any()])
    n_a = len([c for c in ILIUM_A if (arr == c).any()])
    n_b = len([c for c in ILIUM_B if (arr == c).any()])
    return mapping, n_sacrum, (n_a, n_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', default='output/stage1_nnunet_post')
    ap.add_argument('--out-dir', default='D:/TMP/e2e')
    ap.add_argument('--limit', type=int, default=20)
    ap.add_argument('--cases', nargs='+', default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.pred_dir, '*.nii.gz')))
    if args.cases:
        files = [f for f in files if os.path.basename(f)[:-7] in args.cases]
    if args.limit:
        files = files[:args.limit]

    summary = []
    for path in files:
        cid = os.path.basename(path)[:-len('.nii.gz')]
        label_path = os.path.join(args.out_dir, f'{cid}_pengwin.nii.gz')
        start = time.time()
        try:
            mapping, n_sacrum, (n_a, n_b) = to_pengwin_label(path, label_path)
            if n_sacrum > 1:
                raise ValueError(f'骶骨骨折（{n_sacrum} 块），论文方法只支持单侧无名骨骨折')
            if n_a == 0 or n_b == 0:
                raise ValueError(f'缺少一侧髂骨（A{n_a} / B{n_b}）')
            if min(n_a, n_b) > 1:
                raise ValueError(f'双侧髂骨均骨折（A{n_a} / B{n_b}）')

            fmt_path, right_ids, left_ids = adapt_fragment_label(
                label_path, os.path.join(args.out_dir, f'{cid}_paper.nii.gz'))
            output_poly, polylist, frac_pcds = pelvis_regis(
                fmt_path, right_ids, left_ids)
            n_points = output_poly.GetNumberOfPoints()
            msg = (f'ok  A{n_a}/B{n_b}  碎块{len(right_ids) + len(left_ids)}  '
                   f'复位网格 {n_points} 点  {time.time() - start:.0f}s')
            summary.append((cid, 'ok', len(right_ids) + len(left_ids), ''))
        except Exception as exc:  # noqa: BLE001
            msg = f'skip: {exc}'
            summary.append((cid, 'skip', 0, str(exc)))
            if os.environ.get('E2E_DEBUG'):
                traceback.print_exc()
        print(f'{cid}: {msg}', flush=True)

    ok = [s for s in summary if s[1] == 'ok']
    print(f'\n端到端成功 {len(ok)}/{len(summary)} 例')
    for cid, status, n, reason in summary:
        print(f'  {cid}: {status}  fragments={n}  {reason}')

    with open(os.path.join(args.out_dir, 'summary.csv'), 'w', encoding='utf-8') as f:
        f.write('case_id,status,fragments,reason\n')
        for cid, status, n, reason in summary:
            f.write(f'{cid},{status},{n},"{reason}"\n')


if __name__ == '__main__':
    main()
