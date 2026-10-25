# coding = utf-8
"""
用 CTPelvic1K 官方 nnU-Net v1 基线模型做盆腔解剖分割（Stage I 的解剖分割部分）。

CTPelvic1K 的 4 标签定义为：1 骶骨、2 左侧髋骨、3 右侧髋骨、4 腰椎。
本文管线只需要 1/2/3，标签 4 会被丢弃。

依赖：pip install nnunet==1.7.1 --no-deps（只借用其 Generic_UNet 架构与滑窗推理实现）
"""
import os
import pickle
import numpy as np
import SimpleITK as sitk
import torch
from torch import nn

from nnunet.network_architecture.generic_UNet import Generic_UNet
from nnunet.network_architecture.initialization import InitWeights_He

DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    '02_AnatomyCT', 'CTPelvic1K_Models', 'fold_0', '3d_fullres')


class CTPelvic1KSegmenter(object):
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device=None, use_mirroring=False):
        self.model_dir = model_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_mirroring = use_mirroring

        model_file = os.path.join(model_dir, 'model_best.model')
        plans_file = os.path.join(model_dir, 'model_best.model.pkl')
        for path in (model_file, plans_file):
            if not os.path.exists(path):
                raise FileNotFoundError("CTPelvic1K 模型文件缺失: %s" % path)

        with open(plans_file, 'rb') as f:
            trainer_state = pickle.load(f)
        self.plans = trainer_state['plans']
        stage = self.plans['plans_per_stage'][0]

        self.patch_size = tuple(int(v) for v in stage['patch_size'])
        self.spacing = tuple(float(v) for v in stage['current_spacing'])
        self.pool_op_kernel_sizes = stage['pool_op_kernel_sizes']
        self.conv_kernel_sizes = stage['conv_kernel_sizes']
        self.num_classes = self.plans['num_classes'] + 1  # 含背景

        intensity = self.plans['dataset_properties']['intensityproperties'][0]
        self.ct_mean = float(intensity['mean'])
        self.ct_std = float(intensity['sd'])
        self.ct_lower = float(intensity['percentile_00_5'])
        self.ct_upper = float(intensity['percentile_99_5'])

        self.network = self._build_network()
        # 该 checkpoint 是深监督训练得到的，forward 会返回多尺度输出列表；
        # 推理时取最高分辨率输出并做 softmax（对应 v1 的 inference_apply_nonlin）
        import torch.nn.functional as F
        self.network.inference_apply_nonlin = \
            lambda x: F.softmax(x[0] if isinstance(x, (list, tuple)) else x, 1)
        checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.network.load_state_dict(state_dict)
        self.network.to(self.device)
        self.network.eval()
        print("CTPelvic1K 解剖分割模型已加载（epoch %s，patch %s，spacing %s）"
              % (checkpoint.get('epoch', '?'), self.patch_size, np.round(self.spacing, 2)))

    def _build_network(self):
        return Generic_UNet(
            1, self.plans['base_num_features'], self.num_classes, len(self.pool_op_kernel_sizes),
            2, 2, nn.Conv3d, nn.InstanceNorm3d, {'eps': 1e-5, 'affine': True},
            nn.Dropout3d, {'p': 0, 'inplace': True},
            nn.LeakyReLU, {'negative_slope': 1e-2, 'inplace': True},
            True, False, lambda x: x, InitWeights_He(1e-2),
            self.pool_op_kernel_sizes, self.conv_kernel_sizes,
            False, True, True)

    def _resample_to_plans(self, image):
        original_spacing = image.GetSpacing()
        original_size = image.GetSize()
        new_size = [int(round(sz * sp / nsp)) for sz, sp, nsp in
                    zip(original_size, original_spacing, self.spacing)]
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(self.spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetInterpolator(sitk.sitkLinear)
        return resampler.Execute(image)

    def _normalize(self, array):
        array = np.clip(array.astype(np.float32), self.ct_lower, self.ct_upper)
        return (array - self.ct_mean) / self.ct_std

    def predict(self, image):
        """输入 sitk CT，输出与原图同网格的解剖标签（0 背景、1 骶骨、2 左髋、3 右髋）"""
        resampled = self._resample_to_plans(image)
        data = sitk.GetArrayFromImage(resampled).astype(np.float32)  # (z, y, x)
        data = self._normalize(data)[None]  # (1, z, y, x)

        with torch.no_grad():
            predicted_seg, _ = self.network._internal_predict_3D_3Dconv_tiled(
                data, 0.5, self.use_mirroring, (0, 1, 2) if self.use_mirroring else None,
                self.patch_size, None, True, 'constant', {'constant_values': 0}, False, False)

        predicted_seg = np.asarray(predicted_seg, dtype=np.uint8)
        predicted_seg[predicted_seg == 4] = 0  # 丢弃腰椎标签

        seg_image = sitk.GetImageFromArray(predicted_seg)
        seg_image.CopyInformation(resampled)

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        result = resampler.Execute(seg_image)
        result.CopyInformation(image)
        return result


def pelvis_segmentation_by_ctpelvic1k(input_image, model_dir=None, use_mirroring=False):
    segmenter = CTPelvic1KSegmenter(model_dir or os.environ.get('CTPELVIC1K_MODEL_DIR', DEFAULT_MODEL_DIR),
                                    use_mirroring=use_mirroring)
    return segmenter.predict(input_image)
