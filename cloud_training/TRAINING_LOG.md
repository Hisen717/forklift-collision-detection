# 训练日志模板

## 实验信息

- **实验ID**: exp_001
- **日期**: 2026-03-03
- **操作员**: [你的名字]
- **云平台**: 智川云 RTX 3090

## 配置

### 模型配置
- 模型: YOLOv8n
- 预训练权重: yolov8n.pt (COCO)
- 输入大小: 640x640

### 训练配置
- Epochs: 150
- Batch Size: 16
- 学习率: 0.001 → 0.00001
- 优化器: AdamW
- 混合精度: 是
- 早停: patience=50

### 数据配置
- 训练集: [数量] 张
- 验证集: [数量] 张
- 测试集: [数量] 张
- 类别: forklift, person, obstacle

## 训练过程

### 开始时间
- 启动: YYYY-MM-DD HH:MM:SS
- 预计结束: YYYY-MM-DD HH:MM:SS

### 中间检查点

#### Epoch 50
- 时间: HH:MM:SS
- mAP@0.5: 0.XXX
- 损失: 0.XXX
- 成本: ¥XX.XX
- 备注: [观察到的现象]

#### Epoch 100
- 时间: HH:MM:SS
- mAP@0.5: 0.XXX
- 损失: 0.XXX
- 成本: ¥XX.XX
- 备注: [观察到的现象]

### 结束时间
- 完成: YYYY-MM-DD HH:MM:SS
- 总时长: XX.XX 小时

## 最终结果

### 性能指标
- **mAP@0.5**: 0.XXX
- **mAP@0.5:0.95**: 0.XXX
- **Precision**: 0.XXX
- **Recall**: 0.XXX
- **推理速度**: XX FPS (RTX 3090)

### 各类别性能
| 类别 | AP@0.5 | Precision | Recall |
|------|--------|-----------|--------|
| forklift | 0.XXX | 0.XXX | 0.XXX |
| person | 0.XXX | 0.XXX | 0.XXX |
| obstacle | 0.XXX | 0.XXX | 0.XXX |

### 成本统计
- 训练时长: XX.XX 小时
- 总成本: ¥XX.XX
- 剩余预算: ¥XX.XX
- 预算使用率: XX.X%

## 问题与解决

### 遇到的问题
1. [问题描述]
   - 解决方案: [如何解决]
   - 结果: [是否有效]

### 优化尝试
1. [优化措施]
   - 效果: [改进情况]

## 模型文件

- 最佳模型: `runs/train/forklift_yolov8n/weights/best.pt`
- 最后checkpoint: `runs/train/forklift_yolov8n/weights/last.pt`
- 模型大小: XX.X MB
- 已下载到本地: [是/否]

## 下一步计划

- [ ] 在测试集上验证
- [ ] 导出ONNX格式
- [ ] 边缘设备部署测试
- [ ] 性能优化
- [ ] 超参数调优

## 备注

[其他需要记录的信息]

---

## 实验对比

| 实验ID | 模型 | Epochs | Batch | mAP@0.5 | 成本 | 备注 |
|--------|------|--------|-------|---------|------|------|
| exp_001 | YOLOv8n | 150 | 16 | 0.XXX | ¥XX | 基线 |
| exp_002 | YOLOv8n | 200 | 32 | 0.XXX | ¥XX | 增加epochs |
| exp_003 | YOLOv8s | 150 | 16 | 0.XXX | ¥XX | 更大模型 |
