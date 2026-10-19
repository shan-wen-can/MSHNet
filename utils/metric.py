import numpy as np
import torch
from skimage import measure


class IoU_mIoU_PD_FA():
    """IoU / mIoU / Pd / Fa for binary infrared small-target detection.

    update() expects raw logits shaped [B, 1, H, W] and binary labels.
    All metrics share one probability threshold: sigmoid(logit) >= threshold.
    """

    def __init__(self, threshold=0.5, size=256):
        if not 0 <= threshold <= 1:
            raise ValueError('threshold must be between 0 and 1')
        self.threshold = threshold  # 概率阈值
        self.size = size  # 图像边长，用于 FA 归一化
        self.reset()

    def update(self, preds, labels):
        if preds.shape != labels.shape or preds.ndim != 4 or preds.shape[1] != 1:
            raise ValueError('IoU_mIoU_PD_FA expects matching [B, 1, H, W] tensors')

        # 统一二值化口径：模型输出为原始 logit
        pred_bin = torch.sigmoid(preds) >= self.threshold
        label_bin = labels > 0

        preds_np = pred_bin[:, 0].detach().cpu().numpy()
        labels_np = label_bin[:, 0].detach().cpu().numpy()
        self.image_count += preds_np.shape[0]

        for pred, label in zip(preds_np, labels_np):
            tp = int(np.count_nonzero(pred & label))
            fp = int(np.count_nonzero(pred & ~label))
            fn = int(np.count_nonzero(~pred & label))
            union = tp + fp + fn

            self.total_tp += tp
            self.total_fp += fp
            self.total_fn += fn
            # 逐图 IoU：双方都为空时记为 1.0
            self.image_ious.append(1.0 if union == 0 else tp / union)

            self._update_pd_fa(pred, label)

    def _update_pd_fa(self, pred, label):
        # 每张图片独立做连通域分析，避免 batch 内样本互相连接
        pred_regions = measure.regionprops(
            measure.label(pred.astype(np.int64), connectivity=2))
        gt_regions = measure.regionprops(
            measure.label(label.astype(np.int64), connectivity=2))
        self.target += len(gt_regions)

        matched = set()  # 已匹配的预测连通域索引
        for gt in gt_regions:
            gt_centroid = np.asarray(gt.centroid)
            for idx, region in enumerate(pred_regions):
                if idx in matched:
                    continue
                if np.linalg.norm(np.asarray(region.centroid) - gt_centroid) < 3:
                    matched.add(idx)
                    self.PD += 1
                    break

        # 未匹配预测区域的面积和；按索引统计，避免相同面积互相抵消
        self.FA += sum(region.area for idx, region in enumerate(pred_regions)
                       if idx not in matched)

    def get(self):
        union = self.total_tp + self.total_fp + self.total_fn
        if union > 0:
            iou = self.total_tp / union
        else:
            iou = 1.0 if self.image_count > 0 else 0.0

        miou = (sum(self.image_ious) / len(self.image_ious)
                if self.image_ious else 0.0)
        pd = self.PD / self.target if self.target else 0.0
        fa = (self.FA / ((self.size * self.size) * self.image_count)
              if self.image_count else 0.0)
        return iou, miou, pd, fa

    def reset(self):
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.image_ious = []
        self.image_count = 0
        self.target = 0
        self.PD = 0
        self.FA = 0.0
