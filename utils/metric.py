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
        predits = (torch.sigmoid(preds) >= self.threshold).cpu().numpy().astype('int64')
        predits = np.reshape(predits, (self.size, self.size))  #预测二值图
        labelss = (labels > 0).cpu().numpy().astype('int64')
        labelss = np.reshape(labelss, (self.size, self.size))  #标签二值图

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

    def get(self,img_num):

        Final_FA =  self.FA / ((self.size*self.size) * img_num)
        Final_PD = self.PD / self.target if self.target else 0.0

        return Final_FA,Final_PD


    def reset(self):     #清零
        self.FA = 0.0
        self.PD = 0.0
        self.target = 0

class mIoU():

    def __init__(self, nclass):
        super(mIoU, self).__init__()
        self.nclass = nclass
        self.reset()

    def update(self, preds, labels):
        # print('come_ininin')

        correct, labeled = batch_pix_accuracy(preds, labels)
        inter, union = batch_intersection_union(preds, labels, self.nclass)
        self.total_correct += correct
        self.total_label += labeled
        self.total_inter += inter
        self.total_union += union


    def get(self):

        pixAcc = 1.0 * self.total_correct / (np.spacing(1) + self.total_label)
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        mIoU = IoU.mean()
        return pixAcc, mIoU

    def reset(self):

        self.total_inter = 0
        self.total_union = 0
        self.total_correct = 0
        self.total_label = 0




def cal_tp_pos_fp_neg(output, target, nclass, score_thresh):

    predict = (torch.sigmoid(output) > score_thresh).float()
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")

    intersection = predict * ((predict == target).float())

    tp = intersection.sum()
    fp = (predict * ((predict != target).float())).sum()
    tn = ((1 - predict) * ((predict == target).float())).sum()
    fn = (((predict != target).float()) * (1 - predict)).sum()
    pos = tp + fn
    neg = fp + tn
    class_pos= tp+fp

    return tp, pos, fp, neg, class_pos

def batch_pix_accuracy(output, target):

    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")

    assert output.shape == target.shape, "Predict and Label Shape Don't Match"
    predict = (output > 0).float()
    pixel_labeled = (target > 0).float().sum()
    pixel_correct = (((predict == target).float())*((target > 0)).float()).sum()



    assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
    return pixel_correct, pixel_labeled


def batch_intersection_union(output, target, nclass):

    mini = 1
    maxi = 1
    nbins = 1
    predict = (output > 0).float()
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")
    intersection = predict * ((predict == target).float())

    area_inter, _  = np.histogram(intersection.cpu(), bins=nbins, range=(mini, maxi))
    area_pred,  _  = np.histogram(predict.cpu(), bins=nbins, range=(mini, maxi))
    area_lab,   _  = np.histogram(target.cpu(), bins=nbins, range=(mini, maxi))
    area_union     = area_pred + area_lab - area_inter

    assert (area_inter <= area_union).all(), \
        "Error: Intersection area should be smaller than Union area"
    return area_inter, area_union
