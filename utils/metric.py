import  numpy as np
import torch
from skimage import measure

class PD_FA():
    def __init__(self, threshold, size):
        super(PD_FA, self).__init__()
        if not 0 <= threshold <= 1:
            raise ValueError('threshold must be between 0 and 1')
        self.threshold = threshold  #概率阈值
        self.size = size  #图像边长256
        self.image_area_total = [] #全部区域
        self.image_area_match = [] #匹配区域
        self.reset()

    def update(self, preds, labels): #接收预测值和标签
        # 模型输出是原始 logit，先映射为概率再按单一阈值二值化。
        if preds.shape != labels.shape or preds.ndim != 4 or preds.shape[1] != 1:
            raise ValueError('PD_FA expects matching [B, 1, H, W] tensors')

        predits = (torch.sigmoid(preds) >= self.threshold).cpu().numpy().astype('int64')[:, 0]#返回预测[B, H, W]
        labelss = (labels > 0).cpu().numpy().astype('int64')[:, 0]#返回目标[B, H, W]
        self.image_count += predits.shape[0]#图片计数

        for predit, label in zip(predits, labelss):  #取出对应的预测和标签
            self._update_single(predit, label)

    def _update_single(self, predits, labelss):
        # 每张图片独立做连通域分析，避免 batch 内样本互相连接。

        # 联通域分析
        image = measure.label(predits, connectivity=2)#给每个独立的联通区域分配不同的编号
        coord_image = measure.regionprops(image)#对每个联通区域提取属性，返回一个区域属性列表
        label = measure.label(labelss, connectivity=2)#同上
        coord_label = measure.regionprops(label)#同上

        self.target += len(coord_label)#统计标签目标数量
        self.image_area_total = []#统计所有预测目标面积
        self.image_area_match = []#统计可匹配的预测目标面积
        self.distance_match = []#统计匹配的预测点与目标点的距离
        self.dismatch = []#统计未匹配的预测目标面积

        for K in range(len(coord_image)):#添加预测图每个目标面积
            area_image = np.array(coord_image[K].area)
            self.image_area_total.append(area_image)

        for i in range(len(coord_label)):#对标签的所有目标做循环
            centroid_label = np.array(list(coord_label[i].centroid))#得到第i个标签中心坐标
            for m in range(len(coord_image)):#对预测的所有目标做循环
                centroid_image = np.array(list(coord_image[m].centroid))#得到第m个预测中心坐标
                distance = np.linalg.norm(centroid_image - centroid_label)#计算距离，输入值为向量
                area_image = np.array(coord_image[m].area)#得到第m个预测面积
                if distance < 3:
                    self.distance_match.append(distance)#添加匹配的距离
                    self.image_area_match.append(area_image)#添加匹配的预测面积

                    del coord_image[m]#匹配成功删除该预测区域
                    break

        self.dismatch = [x for x in self.image_area_total if x not in self.image_area_match]#统计未匹配的预测目标面积
        self.FA += np.sum(self.dismatch)#统计未匹配的预测到的总像素数量FP
        self.PD += len(self.distance_match)#统计匹配到的数量TP个数

    def get(self):

        Final_FA = self.FA / ((self.size * self.size) * self.image_count) if self.image_count else 0.0
        Final_PD = self.PD / self.target if self.target else 0.0

        return Final_FA,Final_PD


    def reset(self):     #清零
        self.FA = 0.0
        self.PD = 0.0
        self.target = 0
        self.image_count = 0

class mIoU():

    def __init__(self):
        super(mIoU, self).__init__()
        self.reset() #初始化

    def update(self, preds, labels):
        if preds.shape != labels.shape or preds.ndim != 4 or preds.shape[1] != 1:
            raise ValueError('mIoU expects matching [B, 1, H, W] tensors')

        predict = preds[:, 0] > 0
        target = labels[:, 0] > 0
        for pred, label in zip(predict, target):
            pixel_correct = (pred & label).float().sum().item()#TP
            pixel_labeled = label.float().sum().item()#TP+FN
            union = (pred | label).float().sum().item()#TP+FP+FN

            self.total_correct += pixel_correct
            self.total_label += pixel_labeled
            self.image_ious.append(1.0 if union == 0 else pixel_correct / union)


    def get(self):
        pixAcc = self.total_correct / (np.spacing(1) + self.total_label)#准确率
        mean_IoU = (sum(self.image_ious) / len(self.image_ious)
                    if self.image_ious else 0.0)
        return pixAcc, mean_IoU

    def reset(self):
        self.image_ious = []
        self.total_correct = 0.0
        self.total_label = 0.0
