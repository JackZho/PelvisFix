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


def side_stats(arr, classes):
    """返回 (平均 x, 类别数, 最大类别占比)"""
    present = [c for c in sorted(classes) if (arr == c).any()]
    if not present:
        return None, 0, 0.0
    mask = np.isin(arr, present)
    total = int(mask.sum())
    largest = max(int((arr == c).sum()) for c in present)
    x = float(np.nonzero(mask)[2].mean())
    return x, len(present), (largest / total if total else 0.0)


def to_pengwin_label(pred_path, out_path, intact_ratio=0.85):
    """14 类 → PENGWIN 编码。

    论文方法只适用于"骶骨完整 + 单侧无名骨骨折"。仅凭预测判定适用范围时，
    用「模板侧最大骨块占该侧体积的比例」比用碎片计数稳健：健侧被过分割成
    2 块时，最大块仍占绝大多数体积，不应因此判成双侧骨折。

    Returns:
        (映射, 骶骨块数, 患侧块数, 模板侧块数, 模板侧最大块占比, 判定说明)
    """
    img = sitk.ReadImage(pred_path)
    arr = sitk.GetArrayFromImage(img).astype(np.int32)

    xa, na, ra = side_stats(arr, ILIUM_A)
    xb, nb, rb = side_stats(arr, ILIUM_B)
    a_is_left = (xb is None) or (xa is not None and xa > xb)

    # 两侧都无骨块 → 无法复位
    if na == 0 and nb == 0:
        raise ValueError('未预测到任何髂骨')
    # 只有一侧有骨块
    if na == 0 or nb == 0:
        template_is_a = nb > 0
        ratio_t = rb if nb > 0 else ra
        n_frac = na if nb > 0 else nb
    else:
        # 最大骨块占比更高的一侧视为完整健侧（模板侧）
        template_is_a = ra >= rb
        ratio_t = max(ra, rb)
        n_frac = nb if template_is_a else na

    if ratio_t < intact_ratio:
        raise ValueError(
            f'模板侧不完整（最大块占比 {ratio_t:.2f} < {intact_ratio}），疑似双侧骨折')
    if n_frac < 2:
        raise ValueError(f'患侧只有 {n_frac} 块，未检出不连续')

    n_sacrum = len([c for c in SACRUM if (arr == c).any()])

    mapping = {}
    for c in sorted(SACRUM):
        if (arr == c).any():
            mapping[c] = c
    next_left, next_right = 11, 21
    for group, is_a in ((ILIUM_A, True), (ILIUM_B, False)):
        present = [c for c in sorted(group) if (arr == c).any()]
        if not present:
            continue
        if (is_a == template_is_a):
            # 模板侧：把过分割出的次级块并回最大块，保证 Stage II 按数量判患侧时不混淆
            keep = max(present, key=lambda c: int((arr == c).sum()))
            present = [keep]
        for c in present:
            mapping[c] = next_left if (is_a == a_is_left) else next_right
            if is_a == a_is_left:
                next_left += 1
            else:
                next_right += 1

    out = np.zeros_like(arr)
    for old, new in mapping.items():
        out[arr == old] = new
    result = sitk.GetImageFromArray(out.astype(np.uint8))
    result.CopyInformation(img)
    sitk.WriteImage(result, out_path, useCompression=True)

    return mapping, n_sacrum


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
            mapping, n_sacrum = to_pengwin_label(path, label_path)
            if n_sacrum > 1:
                raise ValueError(f'骶骨骨折（{n_sacrum} 块），论文方法只支持单侧无名骨骨折')

            fmt_path, right_ids, left_ids = adapt_fragment_label(
                label_path, os.path.join(args.out_dir, f'{cid}_paper.nii.gz'))
            output_poly, polylist, frac_pcds = pelvis_regis(
                fmt_path, right_ids, left_ids)
            n_points = output_poly.GetNumberOfPoints()
            n_frag = len(right_ids) + len(left_ids)
            msg = (f'ok  碎块{n_frag}  复位网格 {n_points} 点  '
                   f'{time.time() - start:.0f}s')
            summary.append((cid, 'ok', n_frag, ''))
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
