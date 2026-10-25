import os
import argparse
import vtk
import torch
import numpy as np
import SimpleITK as sitk
from Separation_methods.Select_all import frac_zone_detect
from Separation_methods.seg_frac_watershed import seg_frac_by_watershed
from Separation_methods.geometric_stage1 import stage1_from_anatomy
from rebuild_from_segmentation import rebuid_from_seg
from Separation_methods.Pelvis_segmentation import pelvis_segmentation
from Reduction_methods import pelvis_regis
from screw_program_for_software.screw_program import screw_program

device = torch.device('cuda', 0)
SIAMESE_MODEL = os.path.join("model", "dist bce reg VGG-self-attention batch4 size64", "30.pth")


def _load_model_center(seg_image):
    """骶骨（标签 1）的 x 方向质心，用于判断左右侧"""
    array = sitk.GetArrayFromImage(seg_image)
    idx = np.argwhere(array == 1)
    if idx.shape[0] == 0:
        return None
    return float(np.mean(idx[:, 2]))


def adapt_fragment_label(label_path, save_path):
    """
    把 PENGWIN 的骨折块标签（1-10 骶骨、11-20 左侧髋骨、21-30 右侧髋骨）
    转换成论文管线使用的连续标签：1 骶骨，之后依次是左右两侧的骨块。

    Returns:
        save_path: 转换后的标签文件路径
        right_ids: 右侧骨块在转换后标签中的编号列表
        left_ids: 左侧骨块在转换后标签中的编号列表
    """
    image = sitk.ReadImage(label_path)
    array = sitk.GetArrayFromImage(image)

    sacrum_labels = [int(v) for v in np.unique(array) if 1 <= v <= 10]
    if len(sacrum_labels) > 1:
        raise ValueError("该病例骶骨骨折（骶骨标签数 > 1），论文方法只支持单侧无名骨骨折")

    left_labels = [int(v) for v in np.unique(array) if 11 <= v <= 20]
    right_labels = [int(v) for v in np.unique(array) if 21 <= v <= 30]
    if len(left_labels) == 0 or len(right_labels) == 0:
        raise ValueError("标签中缺少完整的左右髋骨，无法做镜像复位")

    new_array = np.zeros_like(array, dtype=np.uint8)
    new_array[np.isin(array, sacrum_labels)] = 1

    left_ids = []
    next_id = 2
    for old_id in left_labels:
        new_array[array == old_id] = next_id
        left_ids.append(next_id)
        next_id += 1

    right_ids = []
    for old_id in right_labels:
        new_array[array == old_id] = next_id
        right_ids.append(next_id)
        next_id += 1

    output = sitk.GetImageFromArray(new_array)
    output.CopyInformation(image)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    sitk.WriteImage(output, save_path)
    return save_path, right_ids, left_ids


def _write_polydata(poly, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetDataModeToBinary()
    writer.SetInputData(poly)
    writer.Write()


def main(input_path, output_seg_path, output_model_path, output_model_screw_path):
    """完整论文管线：CT -> 解剖分割 -> 骨折区域检测 -> 分水岭碎片标记 -> 复位 -> 螺钉规划"""
    reader = sitk.ImageFileReader()
    reader.SetFileName(input_path)
    input_image = reader.Execute()

    predict_label = pelvis_segmentation(input_image)
    predict_label.CopyInformation(input_image)

    if os.path.exists(SIAMESE_MODEL):
        frac_list, position_array, boundbox_index_array, num_frac_list = frac_zone_detect(input_image, predict_label)
        frac_seg_list = seg_frac_by_watershed(frac_list)
        segmentation, label_reguild_path, right_list, left_list = rebuid_from_seg(
            frac_seg_list, predict_label, position_array)
    else:
        # 论文的 Siamese 骨折区域检测权重未公开，改用公开的 FracSegNet 骨折分割模型：
        # CTPelvic1K 解剖标签 + FracSegNet 骨块前景 -> 连通域标号得到碎片
        print("未找到 Siamese 权重 %s，改用 FracSegNet 碎片分离" % SIAMESE_MODEL)
        from Separation_methods.fracsegnet_stage1 import stage1_from_ctpelvic1k_and_fracsegnet
        from Separation_methods.fracsegnet_seg import DEFAULT_MODEL_DIR as FRACSEG_MODEL_DIR
        if os.path.exists(os.path.join(FRACSEG_MODEL_DIR, 'FractureSeg.model')):
            segmentation, left_list, right_list = stage1_from_ctpelvic1k_and_fracsegnet(
                input_image, predict_label)
        else:
            print("未找到 FracSegNet 权重，退回几何碎片分离")
            segmentation, left_list, right_list = stage1_from_anatomy(predict_label)
        os.makedirs('tempt', exist_ok=True)
        label_reguild_path = os.path.join('tempt', 'stage1_fragments.nii.gz')
        sitk.WriteImage(segmentation, label_reguild_path)
        print("Stage I 碎片标签：左侧 %s，右侧 %s" % (left_list, right_list))

    output_poly, polylist, frac_pcds = pelvis_regis(label_reguild_path, right_list, left_list)
    output_screw_poly = screw_program(polylist, frac_pcds)

    segmentation.CopyInformation(input_image)
    writer = sitk.ImageFileWriter()
    writer.SetFileName(output_seg_path)
    writer.Execute(segmentation)

    _write_polydata(output_poly, output_model_path)
    if output_screw_poly is not None:
        _write_polydata(output_screw_poly, output_model_screw_path)
    else:
        print("未规划出螺钉，跳过螺钉模型输出")


def run_from_fragment_label(fragment_label_path, output_seg_path, output_model_path, output_model_screw_path):
    """
    跳过 Stage I 的深度学习检测，直接用已有的骨折块标签驱动 Stage II/III。
    用于复现阶段（论文的 Siamese 权重未公开）以及后续用学习式分割替换 Stage I。
    """
    os.makedirs("tempt", exist_ok=True)
    label_path, right_ids, left_ids = adapt_fragment_label(
        fragment_label_path, os.path.join("tempt", "label_paper_format.nii.gz"))

    output_poly, polylist, frac_pcds = pelvis_regis(label_path, right_ids, left_ids)
    output_screw_poly, screw_info = screw_program(polylist, frac_pcds, return_info=True)

    _write_polydata(output_poly, output_model_path)
    if output_seg_path is not None:
        sitk.WriteImage(sitk.ReadImage(label_path), output_seg_path)

    if output_screw_poly is not None:
        _write_polydata(output_screw_poly, output_model_screw_path)
        print("规划螺钉数量:", len(screw_info))
        for i, info in enumerate(screw_info):
            print("screw %d: center=%s dir=%s forward=%.2f backward=%.2f" % (
                i + 1, np.round(info[1], 2), np.round(info[0], 3), info[4], info[5]))
    else:
        print("未规划出螺钉，跳过螺钉模型输出")

    return output_poly, output_screw_poly, screw_info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="骨盆骨折复位-固定自动规划")
    parser.add_argument('--input', required=True, help="输入 CT（.nii/.nii.gz/.mha）")
    parser.add_argument('--seg', default='output/segmentation.nii.gz')
    parser.add_argument('--model', default='output/reduction.vtp')
    parser.add_argument('--screw', default='output/screw.vtp')
    parser.add_argument('--fragment-label', default=None,
                        help="已有骨折块标签（PENGWIN 编码），提供后跳过 Stage I")
    args = parser.parse_args()

    for path in (args.seg, args.model, args.screw):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    if args.fragment_label:
        run_from_fragment_label(args.fragment_label, args.seg, args.model, args.screw)
    else:
        main(args.input, args.seg, args.model, args.screw)
