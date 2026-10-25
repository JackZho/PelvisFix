# coding = utf-8
"""
把 PENGWIN Task1（100 例 CT + 碎片级标签）转成 nnU-Net v2 数据集。

标签语义（数据集自带）：
    1     骶骨主体        2-4   骶骨次要碎块
    11    一侧髂骨主体    12-16 该侧髂骨碎块
    21    另一侧髂骨主体  22-24 该侧髂骨碎块

torchvision 不需要重排；nnU-Net 要求 label 从 0 连续编号，因此这里做
"实例 ID → 连续类别"的重映射：

    class 1  = 骶骨主体
    class 2..4 = 骶骨碎块（按原 ID 2/3/4）
    class 5  = 髂骨 A 主体（原 11）
    class 6..10 = 髂骨 A 碎块（原 12..16）
    class 11 = 髂骨 B 主体（原 21）
    class 12..14 = 髂骨 B 碎块（原 22..24）

用法：
    python prepare_task1_nnunet.py --raw-dir D:/nnUNet_raw
然后设置 nnUNet_raw/nnUNet_preprocessed/nnUNet_results 环境变量后跑
    nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import SimpleITK as sitk

SRC = r'd:\workspaces\keyan\PelvisFix\01_FractureCT\PENGWIN_Task1'

# 原实例 ID → 连续类别
ID_MAP = {1: 1, 2: 2, 3: 3, 4: 4,
          11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
          21: 11, 22: 12, 23: 13, 24: 14}

LABELS = {
    'background': 0,
    'sacrum_main': 1, 'sacrum_frag2': 2, 'sacrum_frag3': 3, 'sacrum_frag4': 4,
    'ilium_a_main': 5, 'ilium_a_frag2': 6, 'ilium_a_frag3': 7,
    'ilium_a_frag4': 8, 'ilium_a_frag5': 9, 'ilium_a_frag6': 10,
    'ilium_b_main': 11, 'ilium_b_frag2': 12, 'ilium_b_frag3': 13,
    'ilium_b_frag4': 14,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default='D:/nnUNet_raw')
    ap.add_argument('--dataset-id', type=int, default=501)
    ap.add_argument('--name', default='PENGWIN_Task1_Frag')
    args = ap.parse_args()

    out = os.path.join(args.raw_dir, f'Dataset{args.dataset_id:03d}_{args.name}')
    tr_img = os.path.join(out, 'imagesTr')
    tr_lab = os.path.join(out, 'labelsTr')
    os.makedirs(tr_img, exist_ok=True)
    os.makedirs(tr_lab, exist_ok=True)

    cases = sorted(os.path.basename(p)[:-4]
                   for p in glob.glob(os.path.join(SRC, 'labels', '*.mha')))
    for cid in cases:
        src_img = os.path.join(SRC, 'images', f'{cid}.mha')
        src_lab = os.path.join(SRC, 'labels', f'{cid}.mha')

        img = sitk.ReadImage(src_img)
        sitk.WriteImage(img, os.path.join(tr_img, f'{cid}_0000.nii.gz'),
                        useCompression=True)

        lab_arr = sitk.GetArrayFromImage(sitk.ReadImage(src_lab)).astype(np.uint8)
        new = np.zeros_like(lab_arr)
        for old, new_id in ID_MAP.items():
            new[lab_arr == old] = new_id
        lab_img = sitk.GetImageFromArray(new)
        lab_img.CopyInformation(img)
        sitk.WriteImage(lab_img, os.path.join(tr_lab, f'{cid}.nii.gz'),
                        useCompression=True)
        print(f'{cid}: fragments={len(np.unique(new)) - 1}', flush=True)

    dataset_json = {
        'channel_names': {'0': 'CT'},
        'labels': LABELS,
        'numTraining': len(cases),
        'file_ending': '.nii.gz',
    }
    with open(os.path.join(out, 'dataset.json'), 'w') as f:
        json.dump(dataset_json, f, indent=2)

    print(f'\nDataset written to {out}')


if __name__ == '__main__':
    main()
