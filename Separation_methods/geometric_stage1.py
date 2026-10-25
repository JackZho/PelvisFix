# coding = utf-8
"""
几何式 Stage I：CTPelvic1K 解剖分割 + 基于距离变换的分水岭碎片分离。

论文 Stage I 的 Siamese 骨折区域检测权重未公开（model/dist bce reg VGG-self-attention batch4 size64/30.pth），
因此这里用一个几何替代：在每侧髋骨内部做距离变换，以内部极大值为标记做分水岭，
骨块之间的窄颈（骨折断面）会被自然分开；再把过小的区域合并回相邻骨块。

输出标签约定与论文一致：1 = 骶骨，2.. = 一侧骨块，后面依次是另一侧骨块。
"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max


def _crop(mask, margin=3):
    coords = np.argwhere(mask)
    if coords.shape[0] == 0:
        return None
    lower = np.maximum(coords.min(0) - margin, 0)
    upper = np.minimum(coords.max(0) + margin + 1, mask.shape)
    return tuple(slice(l, u) for l, u in zip(lower, upper))


def _region_adjacency(labels, ids):
    """返回 {区域编号: 与它相邻的区域编号集合}"""
    adjacency = {i: set() for i in ids}
    structure = ndimage.generate_binary_structure(3, 1)
    for i in ids:
        dilated = ndimage.binary_dilation(labels == i, structure=structure)
        for j in np.unique(labels[dilated]):
            if j > 0 and j != i:
                adjacency[i].add(int(j))
    return adjacency


def _saddle_height(dist, labels, i, j):
    """两个区域交界处的距离变换最大值，近似“颈部半径”"""
    structure = ndimage.generate_binary_structure(3, 1)
    boundary = ndimage.binary_dilation(labels == i, structure=structure) & (labels == j)
    if not boundary.any():
        return 0.0
    return float(dist[boundary].max())


def _merge_small_regions(labels, mask, spacing, min_volume_mm3):
    """把体积过小的骨块按最大接触面合并到相邻骨块"""
    voxel_volume = float(np.prod(spacing))
    merged = labels.copy()
    while True:
        ids = [int(v) for v in np.unique(merged) if v > 0]
        if len(ids) <= 1:
            break
        volumes = {i: int(np.sum(merged == i)) * voxel_volume for i in ids}
        small = [i for i in ids if volumes[i] < min_volume_mm3]
        if len(small) == 0:
            break
        target = min(small, key=lambda i: volumes[i])

        # 统计与 target 接触最多的邻居
        contact = {}
        for i in ids:
            if i == target:
                continue
            neighbor = ndimage.binary_dilation(merged == target) & (merged == i)
            contact[i] = int(neighbor.sum())
        if len(contact) == 0:
            break
        best = max(contact, key=contact.get)
        if contact[best] == 0:
            break
        merged[merged == target] = best
    return merged


def _merge_wide_necks(labels, dist, saddle_ratio, merge_neck_mm=6.0):
    """
    分水岭会把骨骼的自然凹陷（髂骨翼、髋臼缘、耻骨支）也当成边界。
    只有当两个区域交界处的“颈部半径”足够小时，才认为是真骨折；
    否则合并，避免健康骨被过度切分。

    骨折间隙通常只有几毫米，而耻骨支/髂骨翼这类自然结构的最小半径一般 > 6 mm，
    因此用绝对颈部半径（mm）判别比用相对比例更稳定。
    """
    merged = labels.copy()
    while True:
        ids = [int(v) for v in np.unique(merged) if v > 0]
        if len(ids) <= 1:
            break
        peaks = {i: float(dist[merged == i].max()) for i in ids}
        adjacency = _region_adjacency(merged, ids)

        merge_pair = None
        best_saddle = -1.0
        for i in ids:
            for j in adjacency[i]:
                if j <= i:
                    continue
                saddle = _saddle_height(dist, merged, i, j)
                looks_like_neck = saddle >= saddle_ratio * min(peaks[i], peaks[j])
                if (looks_like_neck or saddle >= merge_neck_mm) and saddle > best_saddle:
                    best_saddle = saddle
                    merge_pair = (i, j)
        if merge_pair is None:
            break
        merged[merged == merge_pair[1]] = merge_pair[0]
    return merged



def separate_bone_fragments(bone_mask, spacing, min_distance_mm=18.0, min_peak_mm=2.5,
                            min_volume_mm3=1200.0, saddle_ratio=0.45, merge_neck_mm=6.0):
    """
    用距离变换分水岭把单块骨分成若干骨块。

    Args:
        bone_mask: 单侧髋骨的二值掩码（numpy，z-y-x）
        spacing: 体素间距（x,y,z）
    Returns:
        labels: 与 bone_mask 同形状的碎片标签（0 背景，1.. 骨块编号）
    """
    boxes = _crop(bone_mask)
    if boxes is None:
        return np.zeros_like(bone_mask, dtype=np.int32)
    mask = bone_mask[boxes].astype(np.uint8)

    # 填充孔洞，避免髓腔/肠道气体造成虚假分割
    mask_img = sitk.GetImageFromArray(mask)
    mask_img.SetSpacing(spacing)
    filled = sitk.BinaryFillhole(mask_img != 0)
    distance = sitk.SignedMaurerDistanceMap(filled, insideIsPositive=True,
                                            squaredDistance=False, useImageSpacing=True)
    dist = sitk.GetArrayFromImage(distance).astype(np.float32)

    min_distance = max(1, int(round(min_distance_mm / float(np.mean(spacing)))))
    peaks = peak_local_max(dist, min_distance=min_distance, threshold_abs=min_peak_mm,
                           exclude_border=False, labels=mask)
    markers = np.zeros_like(dist, dtype=np.int32)
    for idx, (z, y, x) in enumerate(peaks, start=1):
        markers[z, y, x] = idx

    labels = watershed(-dist, markers, mask=mask.astype(bool)).astype(np.int32)
    labels = _merge_wide_necks(labels, dist, saddle_ratio, merge_neck_mm)
    labels = _merge_small_regions(labels, mask, spacing, min_volume_mm3)

    ids = [int(v) for v in np.unique(labels) if v > 0]
    relabel = np.zeros_like(labels)
    for new_id, old_id in enumerate(ids, start=1):
        relabel[labels == old_id] = new_id

    output = np.zeros_like(bone_mask, dtype=np.int32)
    output[boxes] = relabel
    return output


def stage1_from_anatomy(anatomy_image, min_distance_mm=18.0, min_volume_mm3=1200.0):
    """
    Args:
        anatomy_image: CTPelvic1K 风格的解剖标签（1 骶骨、2 左髋、3 右髋）
    Returns:
        label_image: 碎片标签（1 骶骨，之后是左/右侧骨块）
        left_ids, right_ids: 左右骨块在碎片标签中的编号
    """
    spacing = anatomy_image.GetSpacing()
    array = sitk.GetArrayFromImage(anatomy_image)

    sacrum = (array == 1)
    left = (array == 2)
    right = (array == 3)

    output = np.zeros_like(array, dtype=np.int32)
    if sacrum.any():
        output[sacrum] = 1

    next_id = 2
    left_ids, right_ids = [], []
    for mask, id_list in ((left, left_ids), (right, right_ids)):
        if not mask.any():
            continue
        fragments = separate_bone_fragments(mask, spacing, min_distance_mm=min_distance_mm,
                                            min_volume_mm3=min_volume_mm3)
        for old_id in [int(v) for v in np.unique(fragments) if v > 0]:
            output[fragments == old_id] = next_id
            id_list.append(next_id)
            next_id += 1

    result = sitk.GetImageFromArray(output)
    result.CopyInformation(anatomy_image)
    return result, left_ids, right_ids
