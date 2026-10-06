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
    parser.add_argument('--mode', type=str, default='train', help='train or test')
    parser.add_argument('--dataset-dir', type=str, default='dataset/IRSTD-1K')
    parser.add_argument('--weight-path', type=str, default='weight/IRSTD-1K-2026-10-04-21/best_weight.pkl')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--eval-batch-size', type=int, default=32,
                        help='batch size used for validation and test')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--warm-epoch', type=int, default=5)
    parser.add_argument('--base-size', type=int, default=256)
    parser.add_argument('--crop-size', type=int, default=256)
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
        testset = IRSTD_Dataset(args, mode='test')#设置测试集

        loader_options = {
            'num_workers': 4,
            'pin_memory': True,
        }
        self.train_loader = Data.DataLoader(
            trainset, args.batch_size, shuffle=True, drop_last=True, **loader_options)#加载数据
        self.val_loader = Data.DataLoader(
            valset, args.eval_batch_size, drop_last=False, **loader_options)#加载数据
        self.test_loader = Data.DataLoader(
            testset, args.eval_batch_size, drop_last=False, **loader_options)#加载数据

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
            weight = torch.load(args.weight_path, map_location=self.device)#加载裸state_dict
            self.model.load_state_dict(weight)#模型加载权重
            self.warm_epoch = -1

    def train(self, epoch):
        self.model.train()#切换为训练模式
        tbar = tqdm(self.train_loader)#加个进度条
        losses = AverageMeter()
        tag = False #开关，当预热结束设置为TRUE
        for i, (data, mask) in enumerate(tbar):#训练循环
            data = data.to(self.device, non_blocking=True)
            labels = mask.to(self.device, non_blocking=True)#传入GPU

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
    
    def _evaluate(self, loader, tag, description):
        self.model.eval()#切换为评估模式
        self.mIoU.reset()#初始化mIoU
        self.PD_FA.reset()#初始化PD和FA
        tbar = tqdm(loader, desc=description)
        with torch.no_grad():#不更新梯度
            for data, mask in tbar:
                data = data.to(self.device, non_blocking=True)
                labels = mask.to(self.device, non_blocking=True)
                _, pred = self.model(data, tag)
                self.mIoU.update(pred, labels)
                self.PD_FA.update(pred, labels)
                _, mean_IoU = self.mIoU.get()
                tbar.set_description('%s, mIoU %.4f' % (description, mean_IoU))
        FA, PD = self.PD_FA.get()
        _, mean_IoU = self.mIoU.get()
        return FA, PD, mean_IoU

    def val(self, epoch):
        tag = epoch > self.warm_epoch
        FA, PD, mean_IoU = self._evaluate(
            self.val_loader, tag, 'Val Epoch %d' % epoch)
        if mean_IoU > self.best_iou:
            self.best_iou = mean_IoU
            torch.save(self.model.state_dict(), osp.join(self.save_folder, 'best_weight.pkl'))
            with open(osp.join(self.save_folder, 'metric.log'), 'a') as f:
                f.write('{} - {:04d}\t - IoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n'.format(
                    time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())),
                    epoch, self.best_iou, PD, FA * 1000000))

    def test(self):
        if self.mode == 'train':
            weight_path = osp.join(self.save_folder, 'best_weight.pkl')
            weight = torch.load(weight_path, map_location=self.device)
            self.model.load_state_dict(weight)
        FA, PD, mean_IoU = self._evaluate(self.test_loader, True, 'Test')
        print('Test mIoU: %.4f, Pd: %.4f, Fa: %.4f' %
              (mean_IoU, PD, FA * 1000000))
        if self.mode == 'train':
            with open(osp.join(self.save_folder, 'metric.log'), 'a') as f:
                f.write('test\t - IoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n'.format(
                    mean_IoU, PD, FA * 1000000))


         
if __name__ == '__main__':
    args = parse_args()#加载参数
    set_seed(args.seed)
    trainer = Trainer(args)
    
    if trainer.mode=='train':
        for epoch in range( args.epochs):
            trainer.train(epoch)#训练
            validation_interval = 2 if epoch < args.epochs // 2 else 1
            if (epoch + 1) % validation_interval == 0 or epoch == args.epochs - 1:
                trainer.val(epoch)#验证
        trainer.test()#训练结束后使用最佳权重测试
    else:
        trainer.test()
 
