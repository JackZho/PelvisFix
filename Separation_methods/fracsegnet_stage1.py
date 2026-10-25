# coding = utf-8
"""
Stage I 碎片分离：CTPelvic1K 解剖分割 + FracSegNet 骨折分割网络。

论文 Stage I 的 Siamese 骨折区域检测权重未公开，这里用公开的 FracSegNet 二类模型替代：
它的前景是"骨块"（骨折间隙作为背景被排除），把前景做连通域标号即可得到碎片。
由于骨折间隙常常只有 1-2 个体素，直接取连通域会粘连，因此先做 1 体素腐蚀再标号，
最后用分水岭把未分配的骨体素归回最近的骨块。
"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from Separation_methods.fracsegnet_seg import FracSegNetSegmenter

STRUCTURE = np.ones((3, 3, 3), dtype=bool)


def _merge_small_components(labels, voxel_volume, min_volume_mm3):
    """把体积过小的骨块合并到接触面最大的相邻骨块"""
    merged = labels.copy()
    while True:
        ids = [int(v) for v in np.unique(merged) if v > 0]
        if len(ids) <= 1:
            break
        volumes = {i: int(np.sum(merged == i)) * voxel_volume for i in ids}
        small = [i for i in ids if volumes[i] < min_volume_mm3]
        if not small:
            break
        target = min(small, key=lambda i: volumes[i])
        contact = {}
        for i in ids:
            if i == target:
                continue
            contact[i] = int((ndimage.binary_dilation(merged == target, STRUCTURE) & (merged == i)).sum())
        if not contact or max(contact.values()) == 0:
            # 与任何骨块都不相邻的孤立小区域视为噪声（骨外钙化/血管），直接丢弃
            merged[merged == target] = 0
            continue
        merged[merged == target] = max(contact, key=contact.get)
    return merged


def split_side_by_fragments(ct_image, anatomy_image, bone_label, segmenter,
                            min_volume_mm3=1500.0):
    """
    对单侧髋骨做碎片分割。

    Returns:
        labels: 与 CT 同网格的标签图，0 背景，1.. 该侧骨块编号
    """
    anatomy_array = sitk.GetArrayFromImage(anatomy_image)
    bone = anatomy_array == bone_label
    if not bone.any():
        return np.zeros_like(anatomy_array, dtype=np.int32)

    roi = sitk.GetImageFromArray(bone.astype(np.uint8))
    roi.CopyInformation(anatomy_image)
    frac_image = segmenter.predict(ct_image, roi_mask=roi)
    foreground = (sitk.GetArrayFromImage(frac_image) > 0) & bone

    # 骨折间隙通常只有 1-2 体素，先腐蚀再取连通域，避免骨块粘连
    eroded = ndimage.binary_erosion(foreground, structure=STRUCTURE, iterations=1)
    components, count = ndimage.label(eroded, structure=STRUCTURE)
    if count == 0:
        return bone.astype(np.int32)

    spacing = anatomy_image.GetSpacing()
    voxel_volume = float(np.prod(spacing))
    components = _merge_small_components(components, voxel_volume, min_volume_mm3)

    # 未分配的骨体素（原前景边缘、被腐蚀掉的间隙两侧）按距离归到最近骨块
    spacing_zyx = (spacing[2], spacing[1], spacing[0])
    mask_img = sitk.GetImageFromArray(bone.astype(np.uint8))
    mask_img.SetSpacing(spacing)
    distance = sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(mask_img != 0, insideIsPositive=True,
                                     squaredDistance=False, useImageSpacing=True))
    from skimage.segmentation import watershed
    labels = watershed(-distance, components.astype(np.int32), mask=bone).astype(np.int32)
    return labels


def stage1_from_ctpelvic1k_and_fracsegnet(ct_image, anatomy_image, min_volume_mm3=1500.0):
    """
    Args:
        ct_image: 原始 CT（sitk）
        anatomy_image: CTPelvic1K 解剖标签（1 骶骨、2 左髋、3 右髋）
    Returns:
        label_image: 碎片标签（1 骶骨，之后依次是左/右侧骨块）
        left_ids, right_ids: 左右侧骨块标签编号
    """
    segmenter = FracSegNetSegmenter()
    anatomy_array = sitk.GetArrayFromImage(anatomy_image)

    output = np.zeros_like(anatomy_array, dtype=np.int32)
    output[anatomy_array == 1] = 1

    next_id = 2
    left_ids, right_ids = [], []
    for bone_label, id_list in ((2, left_ids), (3, right_ids)):
        fragments = split_side_by_fragments(ct_image, anatomy_image, bone_label,
                                            segmenter, min_volume_mm3=min_volume_mm3)
        for old_id in [int(v) for v in np.unique(fragments) if v > 0]:
            output[fragments == old_id] = next_id
            id_list.append(next_id)
            next_id += 1

    result = sitk.GetImageFromArray(output)
    result.CopyInformation(anatomy_image)
    return result, left_ids, right_ids
