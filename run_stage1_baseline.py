# coding = utf-8
"""
在 PENGWIN Task1 的 CT 上跑论文式 Stage I 基线（CTPelvic1K 解剖分割 +
FracSegNet 碎片分离），输出与原图同网格的碎片标签，供 evaluate_stage1.py 评测。

用法：
    python run_stage1_baseline.py --cases 001 002 003 --out-dir output/stage1_baseline
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Separation_methods.Pelvis_segmentation import pelvis_segmentation
from Separation_methods.fracsegnet_seg import DEFAULT_MODEL_DIR as FRACSEG_DIR
from Separation_methods.fracsegnet_stage1 import stage1_from_ctpelvic1k_and_fracsegnet
from Separation_methods.geometric_stage1 import stage1_from_anatomy

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    '01_FractureCT', 'PENGWIN_Task1')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='+', default=['all'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out-dir', default='output/stage1_baseline')
    ap.add_argument('--no-fracseg', action='store_true',
                    help='不用 FracSegNet，仅几何分水岭（纯论文替代基线）')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(ROOT, 'images', '*.mha')))
    cases = [os.path.basename(p)[:-4] for p in imgs]
    if args.cases != ['all']:
        cases = [c for c in args.cases if c in cases]
    if args.limit:
        cases = cases[:args.limit]

    use_fracseg = (not args.no_fracseg and
                   os.path.exists(os.path.join(FRACSEG_DIR, 'FractureSeg.model')))
    print(f'FracSegNet available: {use_fracseg}')

    for cid in cases:
        out_path = os.path.join(args.out_dir, f'{cid}.nii.gz')
        if os.path.exists(out_path):
            print(f'{cid}: exists, skip')
            continue
        start = time.time()
        img = sitk.ReadImage(os.path.join(ROOT, 'images', f'{cid}.mha'))
        anatomy = pelvis_segmentation(img)
        anatomy.CopyInformation(img)
        if use_fracseg:
            seg, left, right = stage1_from_ctpelvic1k_and_fracsegnet(img, anatomy)
        else:
            seg, left, right = stage1_from_anatomy(anatomy)
        seg.CopyInformation(img)
        sitk.WriteImage(seg, out_path, useCompression=True)
        arr = sitk.GetArrayFromImage(seg)
        print(f'{cid}: {len(np.unique(arr)) - 1} fragments '
              f'(L{len(left)}/R{len(right)}) {time.time() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
