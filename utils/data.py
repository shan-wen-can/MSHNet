import torch.utils.data as Data
import torchvision.transforms as transforms
from PIL import Image, ImageOps, ImageFilter
import os.path as osp
import random

class IRSTD_Dataset(Data.Dataset):
    def __init__(self, args, mode='train'):
        
        dataset_dir = args.dataset_dir

        if mode == 'train':
            txtfile = 'train.txt'
        elif mode == 'val':
            txtfile = 'val.txt'
        elif mode == 'test':
            txtfile = 'test.txt'
        else:
            raise ValueError("Unknown dataset mode: %s" % mode)

        self.list_dir = osp.join(dataset_dir, txtfile) #配置路径
        self.imgs_dir = osp.join(dataset_dir, 'images')#图像
        self.label_dir = osp.join(dataset_dir, 'masks')#目标

        self.names = []
        with open(self.list_dir, 'r') as f:
            self.names += [line.strip() for line in f.readlines()]#读取分类文件，转换为列表


        self.mode = mode
        self.crop_size = args.crop_size#256
        self.base_size = args.base_size#256
        self.transform = transforms.Compose([
            transforms.ToTensor(),#转变为Tensor
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),  #归一化
        ])

    def __getitem__(self, i):
        name = self.names[i]
        img_path = osp.join(self.imgs_dir, name+'.png')#具体图片路径
        label_path = osp.join(self.label_dir, name+'.png')#具体mask路径

        img = Image.open(img_path).convert('RGB')#以RGB格式打开
        mask = Image.open(label_path)#直接打开

        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask)#训练模式图像变换
        elif self.mode in ('val', 'test'):
            img, mask = self._testval_sync_transform(img, mask)#验证模式图像变换
        else:
            raise ValueError("Unkown self.mode")

        
        img, mask = self.transform(img), transforms.ToTensor()(mask)#img转换为tensor并归一化，mask直接归一化
        return img, mask

    def __len__(self):
        return len(self.names)#统计样本数量

    def _sync_transform(self, img, mask):
        # random mirror
        if random.random() < 0.5:#50%的概率
            img = img.transpose(Image.FLIP_LEFT_RIGHT)#对图像左右翻转
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)#对mask左右翻转
        crop_size = self.crop_size#保存裁剪尺寸
        # random scale (short edge)
        long_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))#生成一个128到512之间的整数
        w, h = img.size#得到宽和高
        if h > w:#长边设置为long_size,短边按比例缩放，向上取整
            oh = long_size
            ow = int(1.0 * w * long_size / h + 0.5)
            short_size = ow
        else:
            ow = long_size
            oh = int(1.0 * h * long_size / w + 0.5)
            short_size = oh
        img = img.resize((ow, oh), Image.BILINEAR)#调整尺寸
        mask = mask.resize((ow, oh), Image.NEAREST)#同步调整
        # pad crop
        if short_size < crop_size:#计算要填补的距离
            padh = crop_size - oh if oh < crop_size else 0
            padw = crop_size - ow if ow < crop_size else 0
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)#右边补padw 像素
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)#下边补padh 像素
        # random crop crop_size
        w, h = img.size
        x1 = random.randint(0, w - crop_size)#裁剪位置
        y1 = random.randint(0, h - crop_size)
        img = img.crop((x1, y1, x1 + crop_size, y1 + crop_size))#裁剪
        mask = mask.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        # gaussian blur as in PSP
        if random.random() < 0.5:  #有50%的概率对图像进随机高斯模糊
            img = img.filter(ImageFilter.GaussianBlur(
                radius=random.random()))
        return img, mask


    def _testval_sync_transform(self, img, mask):
        base_size = self.base_size
        img = img.resize((base_size, base_size), Image.BILINEAR)#测试时的验证集只resize
        mask = mask.resize((base_size, base_size), Image.NEAREST)

        return img, mask
