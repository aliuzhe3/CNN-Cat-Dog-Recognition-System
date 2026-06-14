from fastapi import FastAPI, File, UploadFile
import onnxruntime as ort
import numpy as np
from PIL import Image
import io
import os

app = FastAPI(title="基于卷积神经网络的猫狗识别自动化后台系统")

# 【核心修改】：使用动态绝对路径定位当前目录下的 ONNX 模型
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_MODEL_PATH = os.path.join(CURRENT_DIR, 'cat_dog_model.onnx')

# 1. 载入 ONNX 端侧推理引擎
try:
    if os.path.exists(ONNX_MODEL_PATH):
        # 实例化推理会话
        ort_session = ort.InferenceSession(ONNX_MODEL_PATH)
        print(f"✅ ONNX 端侧推理引擎成功加载模型: {ONNX_MODEL_PATH}")
    else:
        print(f"❌ 后台启动失败：在当前目录下未找到端侧模型文件 '{ONNX_MODEL_PATH}'，请先运行 export_onnx.py 导出。")
except Exception as e:
    print(f"❌ ONNX 引擎初始化异常: {e}")

# 2. 图像预处理函数（与训练期特征工程严格对齐）
def preprocess_image(image_bytes):
    # 读取二进制流并转化为 RGB 图像
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    
    # 转换为 numpy 数组并做标准化归一化 [0, 1]
    img_data = np.array(img).astype(np.float32) / 255.0
    
    # ImageNet 标准均值与标准差
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_data = (img_data - mean) / std
    
    # 调整维度顺序：从 (H, W, C) 变换为 ResNet 要求的 (C, H, W)
    img_data = np.transpose(img_data, (2, 0, 1))
    # 增加批次维度，扩展为 (1, C, H, W)
    img_data = np.expand_dims(img_data, axis=0)
    return img_data

# 3. 后台核心响应接口
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not os.path.exists(ONNX_MODEL_PATH):
        return {"status": "error", "message": "端侧模型文件不存在，后台无法提供推理服务。"}
        
    try:
        # 读取上传的文件流
        contents = await file.read()
        input_tensor = preprocess_image(contents)
        
        # 触发 ONNX Runtime 端侧轻量化推理
        input_name = ort_session.get_inputs()[0].name
        ort_inputs = {input_name: input_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        
        # 提取网络输出的 Logits 并通过 Softmax 转换为置信度概率
        logits = ort_outs[0][0]
        exp_logits = np.exp(logits - np.max(logits))  # 减去最大值防数值溢出
        probs = exp_logits / np.sum(exp_logits)
        
        # 决策解析
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        
        CLASS_NAMES = ["猫 (Cat)", "狗 (Dog)"]
        
        # 返回符合后端规范的结构化 JSON 报文
        return {
            "status": "success",
            "filename": file.filename,
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": f"{confidence * 100:.2f}%"
        }
    except Exception as e:
        return {"status": "error", "message": f"图像解析或推理失败: {str(e)}"}

# 启动命令：uvicorn main:app --reload