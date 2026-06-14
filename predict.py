import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import glob
import sys

# --- 基础配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "cat_dog_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model():
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    if not os.path.exists(model_path):
        print(f"❌ 错误：在 {BASE_DIR} 找不到权重文件！")
        sys.exit()
    # 强制使用 weights_only=True，保持输出整洁
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.to(device).eval()

def batch_run():
    model = get_model()
    # 预处理：Resize 是最耗时的，ResNet 要求 224x224
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 扫描所有图片并去重
    exts = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.JPG', '*.PNG']
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(BASE_DIR, e)))
    # 路径去重并排序
    image_list = sorted(list(set([os.path.normpath(f) for f in files])))

    if not image_list:
        print(f"📂 目录下没发现图片！路径：{BASE_DIR}")
        return

    print(f"\n🚀 显卡 {torch.cuda.get_device_name(0)} 已就绪！")
    print(f"📊 准备检测 {len(image_list)} 张图片...\n")
    print(f"{'文件名':<25} | {'识别结果':<10} | {'置信度'}")
    print("-" * 50)

    for path in image_list:
        name = os.path.basename(path)
        try:
            # 1. 加载图片
            img = Image.open(path).convert('RGB')
            # 2. 预处理
            tensor = transform(img).unsqueeze(0).to(device)
            # 3. 推理
            with torch.no_grad():
                out = model(tensor)
                prob = torch.nn.functional.softmax(out[0], dim=0)
                conf, pred = torch.max(prob, 0)
            
            # 4. 打印结果
            label = "猫 (Cat)" if pred.item() == 0 else "狗 (Dog)"
            display_name = (name[:22] + '..') if len(name) > 22 else name
            print(f"{display_name:<25} | {label:<10} | {conf.item()*100:>6.2f}%")

        except Exception as e:
            print(f"⚠️ 跳过文件 {name}: {e}")

if __name__ == "__main__":
    batch_run()