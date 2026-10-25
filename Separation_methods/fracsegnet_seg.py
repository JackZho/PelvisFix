# coding = utf-8
"""
用 FracSegNet 公开的骨折分割网络（nnU-Net v1 二类模型）做 Stage I 的骨折线检测。

模型输出二值骨折线/断面，配合 CTPelvic1K 解剖分割即可把骨块分开：
    骨块 = 解剖骨骼 - 骨折线，再做连通域标号与小骨块处理。

依赖：pip install nnunet==1.7.1 --no-deps
"""
import os
import pickle
import numpy as np
import SimpleITK as sitk
import torch
from torch import nn
import torch.nn.functional as F

from nnunet.network_architecture.generic_UNet import Generic_UNet
from nnunet.network_architecture.initialization import InitWeights_He

DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    '01_FractureCT', 'FracSegNet', 'code', 'inference', 'FractureSegModel')


class FracSegNetSegmenter(object):
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device=None, use_mirroring=False):
        self.model_dir = model_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_mirroring = use_mirroring

        model_file = os.path.join(model_dir, 'FractureSeg.model')
        plans_file = os.path.join(model_dir, 'FractureSeg.model.pkl')
        for path in (model_file, plans_file):
            if not os.path.exists(path):
                raise FileNotFoundError("FracSegNet 模型文件缺失: %s" % path)

        with open(plans_file, 'rb') as f:
            trainer_state = pickle.load(f)
        self.plans = trainer_state['plans']
        stage = self.plans['plans_per_stage'][0]

        self.patch_size = tuple(int(v) for v in stage['patch_size'])
        self.spacing = tuple(float(v) for v in stage['current_spacing'])
        self.pool_op_kernel_sizes = stage['pool_op_kernel_sizes']
        self.conv_kernel_sizes = stage['conv_kernel_sizes']
        self.num_classes = self.plans['num_classes'] + 1

        intensity = self.plans['dataset_properties']['intensityproperties'][0]
        self.ct_mean = float(intensity['mean'])
        self.ct_std = float(intensity['sd'])
        self.ct_lower = float(intensity['percentile_00_5'])
        self.ct_upper = float(intensity['percentile_99_5'])

        self.network = self._build_network()
        self.network.inference_apply_nonlin = \
            lambda x: F.softmax(x[0] if isinstance(x, (list, tuple)) else x, 1)

        checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.network.load_state_dict(state_dict)
        self.network.to(self.device)
        self.network.eval()
        print("FracSegNet 骨折分割模型已加载（epoch %s，patch %s，spacing %s）"
              % (checkpoint.get('epoch', '?'), self.patch_size, np.round(self.spacing, 2)))

    def _build_network(self):
        return Generic_UNet(
            1, self.plans['base_num_features'], self.num_classes,
            len(self.pool_op_kernel_sizes), 2, 2, nn.Conv3d, nn.InstanceNorm3d,
            {'eps': 1e-5, 'affine': True}, nn.Dropout3d, {'p': 0, 'inplace': True},
            nn.LeakyReLU, {'negative_slope': 1e-2, 'inplace': True},
            True, False, lambda x: x, InitWeights_He(1e-2),
            self.pool_op_kernel_sizes, self.conv_kernel_sizes,
            False, True, True)

    def _resample(self, image, spacing):
        new_size = [int(round(sz * sp / nsp)) for sz, sp, nsp in
                    zip(image.GetSize(), image.GetSpacing(), spacing)]
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetInterpolator(sitk.sitkLinear)
        return resampler.Execute(image)

    def predict(self, image, roi_mask=None):
        """
        输入 sitk CT，返回与原图同网格的二值骨折线掩码（1 表示骨折/断面）。
        roi_mask: 可选，仅在 ROI（如骨盆骨骼）内做推理，可显著减少计算量
        """
        original_image = image
        full_shape = sitk.GetArrayFromImage(image).shape
        if roi_mask is not None:
            lower, size = _mask_bounding_box(roi_mask, margin=5)
            image = sitk.RegionOfInterest(image, size=size, index=lower)
            roi_mask = sitk.RegionOfInterest(roi_mask, size=size, index=lower)

            # 官方 inference/extract_ct_regions.py 的预处理：骨外体素置为 min(0, 骨内最小值) - 1，
            # 模型训练时看到的就是这种"只有一块骨"的 CT，直接喂原始 CT 会得到错误结果
            ct_arr = sitk.GetArrayFromImage(image).astype(np.float32)
            roi_arr = sitk.GetArrayFromImage(roi_mask) > 0
            if not roi_arr.any():
                zero = sitk.GetImageFromArray(np.zeros_like(ct_arr, dtype=np.uint8))
                zero.CopyInformation(original_image)
                return zero
            fill_value = min(0.0, float(ct_arr[roi_arr].min())) - 1.0
            ct_arr[~roi_arr] = fill_value
            masked = sitk.GetImageFromArray(ct_arr)
            masked.CopyInformation(image)
            image = masked

        resampled = self._resample(image, self.spacing)
        data = sitk.GetArrayFromImage(resampled).astype(np.float32)
        data = np.clip(data, self.ct_lower, self.ct_upper)
        data = (data - self.ct_mean) / self.ct_std
        data = data[None]

        with torch.no_grad():
            predicted_seg, _ = self.network._internal_predict_3D_3Dconv_tiled(
                data, 0.5, self.use_mirroring, (0, 1, 2) if self.use_mirroring else None,
                self.patch_size, None, True, 'constant', {'constant_values': 0}, False, False)

        predicted_seg = (np.asarray(predicted_seg) > 0).astype(np.uint8)
        seg_image = sitk.GetImageFromArray(predicted_seg)
        seg_image.CopyInformation(resampled)

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        result = resampler.Execute(seg_image)

        if roi_mask is not None:
            # 把 ROI 内的推理结果嵌回原图坐标系（数组顺序为 z-y-x）
            full = np.zeros(full_shape, dtype=np.uint8)
            inner = sitk.GetArrayFromImage(result)
            z0, y0, x0 = lower[2], lower[1], lower[0]
            full[z0:z0 + size[2], y0:y0 + size[1], x0:x0 + size[0]] = inner
            result = sitk.GetImageFromArray(full)
        result.CopyInformation(original_image)
        return result


def _mask_bounding_box(mask_image, margin=5):
    """返回 (x,y,z) 的起始索引与尺寸"""
    array = sitk.GetArrayFromImage(mask_image)  # (z, y, x)
    coords = np.argwhere(array > 0)
    lower_zyx = np.maximum(coords.min(0) - margin, 0)
    upper_zyx = np.minimum(coords.max(0) + margin + 1, array.shape)
    lower_xyz = [int(v) for v in lower_zyx[::-1]]
    size_xyz = [int(u - l) for u, l in zip(upper_zyx[::-1], lower_xyz)]
    return lower_xyz, size_xyz


def fracture_mask_by_fracsegnet(image, roi_mask=None, model_dir=None, use_mirroring=False):
    segmenter = FracSegNetSegmenter(
        model_dir or os.environ.get('FRACSEGNET_MODEL_DIR', DEFAULT_MODEL_DIR),
        use_mirroring=use_mirroring)
    return segmenter.predict(image, roi_mask=roi_mask)
