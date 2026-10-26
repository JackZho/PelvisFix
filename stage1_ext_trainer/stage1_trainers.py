# coding = utf-8
"""
Stage I 碎片分割的轻量 nnU-Net 训练器。

本地只有 RTX 5060 Laptop（8 GB），nnU-Net 默认的 250 epoch × 250 iteration
在 3d_fullres 上单 epoch 超过 30 分钟，无法在可接受时间内完成。这里保持
nnU-Net 的全部训练机制（过采样、数据增广、深监督、Dice+CE 损失、poly LR），
只把迭代预算降到 2d 配置下的 100 iteration × 80 epoch。

用法（外部训练器）：
    set nnUNet_extTrainer=<本文件绝对路径>
    nnUNetv2_train 501 2d 0 -tr nnUNetTrainerStage1Quick
"""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerStage1Quick(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 80
        self.num_iterations_per_epoch = 100
        self.num_val_iterations_per_epoch = 20

    def perform_actual_validation(self, save_probabilities: bool = False):
        """跳过 nnU-Net 训练结束时的全量验证。

        Windows 上 20 例滑窗推理后的指标汇总会触发 "paging file is too small"（error 1450），
        而本项目的 Stage I 评测统一走 evaluate_stage1.py（Hungarian 实例匹配），
        因此这里直接跳过，避免每折训练结束都白跑 40 分钟再崩溃。
        """
        self.print_to_log_file('skip perform_actual_validation (use evaluate_stage1.py)')
