import torch
import torch.nn as nn
from torchvision import models
import os

def export_to_onnx(pth_path, onnx_path):
    # 1. 重新构建 ResNet18 架构
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    # 使用 CPU 进行导出准备（端侧无依赖验证通用环境）
    device = torch.device("cpu") 
    
    # 2. 验证并加载权重
    if os.path.exists(pth_path):
        model.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
        model.eval()
        print(f"✅ 成功读取 PyTorch 权重: {pth_path}")
    else:
        print(f"❌ 未找到权重文件: {pth_path}\n请检查该文件是否与当前脚本在同一目录下。")
        return

    # 3. 创建符合 ResNet18 标准输入的虚拟 Tensor: (1张图, 3通道, 224x224分辨率)
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    
    # 4. 执行 ONNX 端侧模型导出
    print("⏳ 正在转换并优化模型结构...")
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path, 
        export_params=True,        # 导出模型权重
        opset_version=11,          # 通用算子版本
        do_constant_folding=True,  # 执行常量折叠优化
        input_names=['input'],     # 输入节点名
        output_names=['output']    # 输出节点名
    )
    print(f"🚀 端侧轻量化模型导出成功！已保存至:\n👉 {onnx_path}")

if __name__ == "__main__":
    # 【核心修改】：利用 __file__ 动态获取当前脚本所在文件夹的绝对路径，彻底根治找不到文件的问题
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 动态拼接输入与输出文件的绝对路径
    ABS_PTH_PATH = os.path.join(CURRENT_DIR, 'cat_dog_model.pth')
    ABS_ONNX_PATH = os.path.join(CURRENT_DIR, 'cat_dog_model.onnx')
    
    export_to_onnx(ABS_PTH_PATH, ABS_ONNX_PATH)