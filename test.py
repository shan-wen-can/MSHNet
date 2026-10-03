import os
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from model.MSHNet import MSHNet

ROOT   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(ROOT, 'dataset', 'IRSTD-1K')
WEIGHT = os.path.join(ROOT, 'weight', 'IRSTD-1K-2026-09-22-22', 'best_weight.pkl')
OUT    = os.path.join(ROOT, 'resault', os.path.basename(DATA) + '-MSHNet')   # resault/<数据集>-MSHNet/

BASE     = 256      # 送网络的输入尺寸，需与训练的 --base-size 一致
LABEL_H  = 32       # 顶部标签条高度
THRESH   = 0.5      # 二值化阈值；等价于 logit > 0，与 main.py 里 mIoU/PD_FA 的口径一致

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 与训练/测试时的预处理保持一致（utils/data.py:36-39 的 ToTensor + Normalize）
tf = T.Compose([T.ToTensor(),
                T.Normalize([.485, .456, .406], [.229, .224, .225])])

model = MSHNet(3).to(device)
model.load_state_dict(torch.load(WEIGHT, map_location=device))
model.eval()

try:
    font = ImageFont.truetype('arial.ttf', 22)
except OSError:                                     # 找不到字体时退回默认位图字体
    font = ImageFont.load_default()

os.makedirs(OUT, exist_ok=True)
names = [l.strip() for l in open(os.path.join(DATA, 'test.txt'), encoding='utf-8') if l.strip()]

with torch.no_grad():
    for name in tqdm(names):
        img = Image.open(os.path.join(DATA, 'images', name + '.png')).convert('RGB')
        W, H = img.size

        # 预测：缩到 BASE 送网络；warm_flag=True 才会走完整的 final 融合路径
        x = tf(img.resize((BASE, BASE), Image.BILINEAR)).unsqueeze(0).to(device)
        prob = torch.sigmoid(model(x, True)[1])[0, 0].cpu().numpy()

        # 预测图还原到原图尺寸（NEAREST 保留二值边界），mask 直接用原始标注
        pred = Image.fromarray(((prob > THRESH) * 255).astype('uint8')) \
                    .resize((W, H), Image.NEAREST).convert('RGB')
        mask = Image.open(os.path.join(DATA, 'masks', name + '.png')).convert('L').convert('RGB')

        # 横向拼接 + 各面板顶部标注
        canvas = Image.new('RGB', (W * 3, H + LABEL_H), 'white')
        draw = ImageDraw.Draw(canvas)
        for k, (panel, label) in enumerate([(img, 'img'), (mask, 'mask'), (pred, 'pred')]):
            canvas.paste(panel, (W * k, LABEL_H))
            tw = draw.textlength(label, font=font)
            th = getattr(font, 'size', 11)
            draw.text((W * k + (W - tw) / 2, (LABEL_H - th) / 2),
                      label, fill='black', font=font)
        canvas.save(os.path.join(OUT, name + '.png'))

print(f'完成：{len(names)} 张 -> {OUT}')
