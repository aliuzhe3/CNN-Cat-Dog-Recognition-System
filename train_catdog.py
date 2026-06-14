import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from PIL import Image
import os

# ==========================================
# 1. 配置参数
# ==========================================
data_dir = "./PetImages"  # 确保你的 PetImages 文件夹在同一目录下
batch_size = 32           # RTX 3060 跑 32 很稳
epochs = 5                
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 坏图过滤器 (解决 UnidentifiedImageError)
# ==========================================
def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()  # 检查文件是否损坏
        return True
    except:
        return False

# ==========================================
# 3. 数据预处理与加载
# ==========================================
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print("正在扫描数据集并剔除损坏图片（如 Dog/11702.jpg）...")
full_dataset = datasets.ImageFolder(
    data_dir, 
    transform=data_transforms,
    is_valid_file=is_valid_image  # 自动过滤坏图
)

# 划分训练集(80%)和验证集(20%)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size)

print(f"数据集加载完毕！有效图片总数: {len(full_dataset)}")
print(f"训练集大小: {train_size}, 验证集大小: {val_size}")

# ==========================================
# 4. 构建模型 (ResNet18 迁移学习)
# ==========================================
print("正在加载预训练模型...")
model = models.resnet18(weights='DEFAULT')
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)  # 分类：猫、狗
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 5. 训练循环
# ==========================================
print(f"正在使用 {torch.cuda.get_device_name(0)} 开始训练...")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # 每 100 个 batch 打印一次进度
        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    print(f"--- Epoch {epoch+1} 结束，平均 Loss: {running_loss/len(train_loader):.4f} ---")

# ==========================================
# 6. 保存模型
# ==========================================
torch.save(model.state_dict(), "cat_dog_model.pth")
print("\n" + "="*30)
print("恭喜！模型已保存为: cat_dog_model.pth")
print("="*30)