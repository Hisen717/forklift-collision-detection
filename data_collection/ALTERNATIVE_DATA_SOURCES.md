# 数据收集替代方案

由于COCO官方源在中国访问速度极慢（经常超时），我们提供以下替代方案：

## 方案1：使用Roboflow Universe（推荐）

Roboflow提供了大量预处理的叉车相关数据集，无需手动下载COCO。

### 步骤：

1. 访问 https://universe.roboflow.com/
2. 搜索相关数据集：
   - "forklift detection"
   - "warehouse safety"
   - "person detection"
   - "vehicle detection"

3. 选择合适的数据集，点击"Download"
4. 选择格式：YOLOv8
5. 下载到 `datasets/roboflow/` 目录

### 推荐数据集：

- **Forklift Detection**: https://universe.roboflow.com/search?q=forklift
- **Warehouse Safety**: https://universe.roboflow.com/search?q=warehouse
- **Person Detection**: https://universe.roboflow.com/search?q=person+detection

## 方案2：手动下载COCO标注文件

如果你有稳定的VPN或代理，可以手动下载：

### 步骤：

1. 使用浏览器或下载工具（IDM、迅雷等）下载：
   ```
   http://images.cocodataset.org/annotations/annotations_trainval2017.zip
   ```
   文件大小：241MB

2. 将下载的文件放到：
   ```
   .\datasets\raw\coco\annotations.zip
   ```

3. 运行脚本继续处理：
   ```bash
   python download_coco_simple.py --output ../datasets --max-images 1500
   ```

## 方案3：使用百度网盘分享（如果有）

如果有人已经下载好COCO数据集，可以通过百度网盘分享。

## 方案4：跳过COCO，使用其他数据源

修改数据收集策略，使用更容易获取的数据：

1. **Open Images V7**（有中国镜像）
2. **YouTube视频抽帧**（需要代理）
3. **合成数据**（使用仿真工具）
4. **Roboflow Universe**（最推荐）

## 当前建议

**立即行动**：使用Roboflow Universe

1. 访问 https://universe.roboflow.com/
2. 搜索 "forklift" 或 "warehouse"
3. 下载2-3个相关数据集（通常每个500-2000张图）
4. 合并数据集
5. 开始训练

**优势**：
- 数据已标注好（YOLO格式）
- 下载速度快
- 质量有保证
- 可以立即开始训练

**预计时间**：30分钟内完成数据准备

---

需要我帮你：
1. 创建Roboflow数据集下载脚本？
2. 或者提供其他数据源的下载方案？
