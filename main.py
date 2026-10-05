from utils.data import *
from utils.metric import *
from argparse import ArgumentParser
import torch.utils.data as Data
from model.MSHNet import *
from model.loss import *
from torch.optim import Adagrad
from tqdm import tqdm
import os.path as osp
import os
import time
import random
import numpy as np


def set_seed(seed):
    """Set random seeds used by training for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def parse_args():
    parser = ArgumentParser(description='Implement of model')
    parser.add_argument('--dataset-dir', type=str, default='dataset/NUDT-SIRST')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--warm-epoch', type=int, default=5)
    parser.add_argument('--base-size', type=int, default=256)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--mode', type=str, default='train',help='train or test')
    parser.add_argument('--weight-path', type=str, default='weight/NUDT-SIRST-2026-09-25-21/best_weight.pkl')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed for reproducible training')
    parser.add_argument('--pd-fa-threshold', type=float, default=0.5,
                        help='sigmoid probability threshold used by PD_FA')
    args = parser.parse_args()
    return args

class Trainer(object):
    def __init__(self, args):
        assert args.mode == 'train' or args.mode == 'test'

        self.args = args
        self.mode = args.mode #train模式或者test模式

        trainset = IRSTD_Dataset(args, mode='train')#设置训练集
        valset = IRSTD_Dataset(args, mode='val')#设置验证集

        self.train_loader = Data.DataLoader(trainset, args.batch_size, shuffle=True, drop_last=True)#加载数据
        self.val_loader = Data.DataLoader(valset, 1, drop_last=False)#加载数据

        device = torch.device('cuda')
        self.device = device #设置GPU训练

        model = MSHNet(3)#建立网络，C=3
        model.to(device)
        self.model = model
        #设置优化器
        self.optimizer = Adagrad(filter(lambda p: p.requires_grad, self.model.parameters()), lr=args.lr)

        self.down = nn.MaxPool2d(2, 2)#配置下采样池化层
        self.loss_fun = SLSIoULoss()  #配置损失函数
        self.PD_FA = PD_FA(args.pd_fa_threshold, args.base_size)#传入概率阈值和图像边长
        self.mIoU = mIoU()#二分类任务无需传入类别数
        self.best_iou = 0 #记录最好的IOU
        self.warm_epoch = args.warm_epoch#先用最浅的输出把主干网络训稳，再打开深监督和融合层

        if args.mode=='train':
            #设置保存路径：weight/<数据集名>-<年-月-日-时>/（相对项目根目录，父目录会自动创建）
            dataset_name = os.path.basename(args.dataset_dir.rstrip('/\\'))
            self.save_folder = 'weight/%s-%s'%(dataset_name, time.strftime('%Y-%m-%d-%H', time.localtime(time.time())))
            os.makedirs(self.save_folder, exist_ok=True)
        if args.mode=='test':
            weight = torch.load(args.weight_path)#加载权重
            #官方.tar外层是字典（键为'state_dict'），本仓库训练保存的是裸state_dict，两种都兼容
            if isinstance(weight, dict) and 'state_dict' in weight:
                weight = weight['state_dict']
            self.model.load_state_dict(weight)#模型加载权重
            self.warm_epoch = -1

    def train(self, epoch):
        self.model.train()#切换为训练模式
        tbar = tqdm(self.train_loader)#加个进度条
        losses = AverageMeter()
        tag = False #开关，当预热结束设置为TRUE
        for i, (data, mask) in enumerate(tbar):#训练循环
            data,labels = data.to(self.device),mask.to(self.device)#传入GPU

            if epoch>self.warm_epoch:#预热判断
                tag = True
            #masks：4个尺度组成的list
            #pred：4个尺度的融合预测
            masks, pred = self.model(data, tag)
            loss = 0

            loss = loss + self.loss_fun(pred, labels, self.warm_epoch, epoch)#计算损失
            for j in range(len(masks)):#len(masks)有4个，尺寸分别为256、128、64、32
                if j>0:#跳过第一轮
                    labels = self.down(labels)#之后每一轮都对目标做下采样，使masks与labels大小对应
                loss = loss + self.loss_fun(masks[j], labels, self.warm_epoch, epoch)#计算损失
                
            loss = loss / (len(masks)+1)#计算平均损失5份
        
            self.optimizer.zero_grad()#经典3件套
            loss.backward()
            self.optimizer.step()
       
            losses.update(loss.item(), pred.size(0))#传入损失值和batch大小
            tbar.set_description('Epoch %d, loss %.4f' % (epoch, losses.avg))#进度条动态更新
    
    def test(self, epoch):
        self.model.eval()#切换为评估模式
        self.mIoU.reset()#初始化mIoU
        self.PD_FA.reset()#初始化PD和FA
        tbar = tqdm(self.val_loader)
        tag = False#关闭标签
        with torch.no_grad():#不更新梯度
            for i, (data, mask) in enumerate(tbar):
                data, labels = data.to(self.device), mask.to(self.device)  # 传入GPU

                if epoch>self.warm_epoch:
                    tag = True

                loss = 0
                _, pred = self.model(data, tag)#得到预测结果
                # loss += self.loss_fun(pred, mask,self.warm_epoch, epoch)#也可以不计算损失

                self.mIoU.update(pred, labels)#更新mIoU（labels 是已搬到GPU的mask副本）
                self.PD_FA.update(pred, labels)#更新PD和FA
                _, mean_IoU = self.mIoU.get()
                tbar.set_description('Epoch %d, IoU %.4f' % (epoch, mean_IoU))  # 设置进度条
            FA, PD = self.PD_FA.get(len(self.val_loader))#得到PD和FA
            _, mean_IoU = self.mIoU.get()#测试完成后统一计算平均mIoU
            
            if self.mode == 'train':
                if mean_IoU > self.best_iou:
                    self.best_iou = mean_IoU  #记录最佳mIoU
                    torch.save(self.model.state_dict(), self.save_folder+'/best_weight.pkl')#保存模型
                    with open(osp.join(self.save_folder, 'metric.log'), 'a') as f:
                        f.write('{} - {:04d}\t - IoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n' .
                            format(time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time())), 
                                epoch, self.best_iou, PD, FA * 1000000))#写日志
 
            elif self.mode == 'test':#测试模式直接打印
                print('mIoU: '+str(mean_IoU)+'\n')
                print('Pd: '+str(PD)+'\n')
                print('Fa: '+str(FA*1000000)+'\n')


         
if __name__ == '__main__':
    args = parse_args()#加载参数
    set_seed(args.seed)
    trainer = Trainer(args)
    
    if trainer.mode=='train':
        for epoch in range( args.epochs):
            trainer.train(epoch)#训练
            trainer.test(epoch)#测试
    else:
        trainer.test(1)
 
