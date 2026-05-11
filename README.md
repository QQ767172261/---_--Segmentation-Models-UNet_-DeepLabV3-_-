基于 语义分割模型_使用 Segmentation Models  U-Net/ DeepLabV3+来完成任务训练遥感滑坡及泥石流分割数据集_完成对泥石流滑坡数据集的分割
@[toc]

遥感图像滑坡-泥石流分割数据集 ，2285张，voc标注方式
2类，标注数量：
Debris-flow: 429
landslide: 6079
image num: 2285
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b8e70e7d673049eb8a24a06dafec0ea9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7ffb85dad21540a28565d6d2c9e1f011.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ea044193aaf143fab09456588f343e59.png)
需要为每个像素分配一个类别标签（背景、滑坡、泥石流）。因此，YOLOv8 不适合这种任务，因为它是一个目标检测模型。

以下是基于 **语义分割模型** 的完整流程，

---

### **1. 环境搭建**
确保安装了 Python 和必要的依赖库。推荐使用 `conda` 创建虚拟环境。

```bash
# 安装 conda（如果未安装）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 创建虚拟环境
conda create -n segmentation_env python=3.9
conda activate segmentation_env

# 安装 PyTorch 和 torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
# 如果没有 GPU，可以使用 CPU 版本：
# pip install torch torchvision torchaudio

# 安装 ultralytics (支持 YOLOv8 分割)
pip install ultralytics

# 其他依赖库
pip install opencv-python matplotlib numpy lxml
```

---

### **2. 数据准备**
假设你的数据集是 Pascal VOC 格式标注的（XML 文件），需要将其转换为语义分割所需的掩码格式（Mask）。

#### **2.1 Pascal VOC 到 Mask 转换**
以下脚本将 Pascal VOC 格式的 XML 文件转换为掩码图像（PNG 格式）：

```python
import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np

def convert_voc_to_mask(voc_dir, image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # 遍历所有 XML 文件
    for xml_file in os.listdir(voc_dir):
        if not xml_file.endswith('.xml'):
            continue

        tree = ET.parse(os.path.join(voc_dir, xml_file))
        root = tree.getroot()

        img_size = root.find('size')
        img_w = int(img_size.find('width').text)
        img_h = int(img_size.find('height').text)

        # 创建空白掩码
        mask = np.zeros((img_h, img_w), dtype=np.uint8)

        for obj in root.findall('object'):
            class_name = obj.find('name').text
            bbox = obj.find('bndbox')

            xmin = int(float(bbox.find('xmin').text))
            ymin = int(float(bbox.find('ymin').text))
            xmax = int(float(bbox.find('xmax').text))
            ymax = int(float(bbox.find('ymax').text))

            # 类别索引
            class_id = ['Debris-flow', 'landslide'].index(class_name) + 1  # 背景为 0

            # 填充掩码
            mask[ymin:ymax, xmin:xmax] = class_id

        # 保存掩码图像
        mask_file = os.path.splitext(xml_file)[0] + '.png'
        cv2.imwrite(os.path.join(output_dir, mask_file), mask)

# 示例调用
convert_voc_to_mask('path/to/voc_annotations', 'path/to/images', 'path/to/masks')
```

---

### **3. 数据划分**
按照 8:1:1 的比例划分训练集、验证集和测试集。

```python
import os
import random
import shutil

def split_dataset(image_dir, mask_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/test'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks/test'), exist_ok=True)

    images = os.listdir(image_dir)
    random.shuffle(images)

    train_split = int(len(images) * train_ratio)
    val_split = int(len(images) * (train_ratio + val_ratio))

    train_images = images[:train_split]
    val_images = images[train_split:val_split]
    test_images = images[val_split:]

    for img in train_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/train', img))
        shutil.copy(os.path.join(mask_dir, os.path.splitext(img)[0] + '.png'),
                    os.path.join(output_dir, 'masks/train', os.path.splitext(img)[0] + '.png'))

    for img in val_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/val', img))
        shutil.copy(os.path.join(mask_dir, os.path.splitext(img)[0] + '.png'),
                    os.path.join(output_dir, 'masks/val', os.path.splitext(img)[0] + '.png'))

    for img in test_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/test', img))
        shutil.copy(os.path.join(mask_dir, os.path.splitext(img)[0] + '.png'),
                    os.path.join(output_dir, 'masks/test', os.path.splitext(img)[0] + '.png'))

# 示例调用
split_dataset('path/to/images', 'path/to/masks', 'path/to/split_data')
```

---

### **4. 数据配置**
创建 `data.yaml` 文件，定义数据集路径和类别信息：

```yaml
train: path/to/split_data/images/train
val: path/to/split_data/images/val
test: path/to/split_data/images/test

nc: 3  # 类别数量（背景、滑坡、泥石流）
names: ['background', 'Debris-flow', 'landslide']  # 类别名称
```

---

### **5. 模型训练**
使用 **YOLOv8 分割版本** 进行训练。

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n-seg.pt')  # 可选择其他模型：'yolov8s-seg.pt', 'yolov8m-seg.pt'

# 配置超参数并训练
model.train(data='path/to/data.yaml', epochs=100, batch=16, imgsz=640, device=0)  # 使用 GPU
```

---

### **6. 模型推理**
训练完成后，可以加载模型进行推理。

#### **单张图片推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/segment/train/weights/best.pt')

# 推理单张图片
results = model('path/to/image.jpg')

# 可视化结果
results.show()
```

#### **批量推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/segment/train/weights/best.pt')

# 批量推理
results = model(['path/to/image1.jpg', 'path/to/image2.jpg'])

# 保存结果
for i, r in enumerate(results):
    r.save(filename=f'result_{i}.jpg')
```

---

### **7. 性能评估**
使用验证集评估模型性能。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/segment/train/weights/best.pt')

# 评估模型
metrics = model.val()  # 自动使用验证集
print(metrics.segment.map)  # mAP@0.5
print(metrics.segment.map50)  # mAP@0.5:0.95
```

---

