# coding = utf-8
"""
Stage I 后处理（Ours-2）：对 nnU-Net 多类碎片预测做几何清理。

动机：2d nnU-Net 直接预测 14 类碎片，容易产生"孤立小块"和"类别碎片化"，
表现为碎片数误差与多块吞并计数偏高。这里按几何规则做最小清理：

  1. 按类别取 26 邻域连通域，体积 < min_mm3 的孤立块是噪声；
  2. 该块与某前景类别的接触面 >= 与背景的接触面，则并入接触最大的前景类别，
     否则视为骨外噪声直接置 0（背景）；
  3. 重复若干轮直到稳定（轮数上限避免退化）。

为控制耗时，每个类别只在自身的包围盒内做连通域标号。

用法：
    python postprocess_stage1.py --pred-dir output/stage1_nnunet \
        --out-dir output/stage1_nnunet_post --min-mm3 1500
"""
import argparse
import glob
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

STRUCTURE = np.ones((3, 3, 3), dtype=bool)


def _bbox_with_pad(shape, sl):
    """在 sl 外扩 1 体素，且不越界"""
    out = []
    for dim, s in zip(shape, sl):
        lo = max(0, s.start - 1)
        hi = min(dim, s.stop + 1)
        out.append(slice(lo, hi))
    return tuple(out)


def cleanup_small_blobs(labels, voxel_mm3, min_mm3, max_iter=3):
    out = labels.copy()
    min_vox = max(1, int(round(min_mm3 / voxel_mm3)))
    shape = out.shape

    for _ in range(max_iter):
        changed = False
        for cls in [int(v) for v in np.unique(out) if v > 0]:
            class_mask = out == cls
            sl = ndimage.find_objects(class_mask.astype(np.uint8))[0]
            window = _bbox_with_pad(shape, sl)
            local = class_mask[window]
            comp, n = ndimage.label(local, structure=STRUCTURE)
            if n <= 1:
                continue
            sizes = np.bincount(comp.ravel(), minlength=n + 1)
            small = [i for i in range(1, n + 1) if sizes[i] < min_vox]
            if not small:
                continue
            objs = ndimage.find_objects(comp)
            out_window = out[window]
            for ci in small:
                sub = _bbox_with_pad(local.shape, objs[ci - 1])
                blob = comp[sub] == ci
                neigh = out_window[sub][ndimage.binary_dilation(blob, STRUCTURE) & ~blob]
                if neigh.size == 0:
                    continue
                vals, counts = np.unique(neigh, return_counts=True)
                bg = counts[vals == 0]
                fg = vals > 0
                if not fg.any() or (bg.size and bg[0] >= counts[fg].max()):
                    out_window[sub][blob] = 0
                else:
                    out_window[sub][blob] = vals[fg][np.argmax(counts[fg])]
                changed = True
            out[window] = out_window
        if not changed:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', default='output/stage1_nnunet')
    ap.add_argument('--out-dir', default='output/stage1_nnunet_post')
    ap.add_argument('--min-mm3', type=float, default=1500.0)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.pred_dir, '*.nii.gz')))
    if args.limit:
        files = files[:args.limit]

    for path in files:
        cid = os.path.basename(path)[:-len('.nii.gz')]
        out_path = os.path.join(args.out_dir, cid + '.nii.gz')
        if os.path.exists(out_path):
            continue
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img).astype(np.int32)
        voxel_mm3 = float(np.prod(img.GetSpacing()))
        cleaned = cleanup_small_blobs(arr, voxel_mm3, args.min_mm3)
        result = sitk.GetImageFromArray(cleaned.astype(np.uint8))
        result.CopyInformation(img)
        sitk.WriteImage(result, out_path, useCompression=True)
        n_before = len([v for v in np.unique(arr) if v > 0])
        n_after = len([v for v in np.unique(cleaned) if v > 0])
        print(f'{cid}: classes {n_before} -> {n_after}', flush=True)


if __name__ == '__main__':
    main()
