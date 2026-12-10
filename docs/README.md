# 叉车碰撞检测系统 - 文档索引

**版本**: v1.0
**发布日期**: 2026-03-10

---

## 📚 文档概览

本系统提供完整的文档体系，涵盖从入门到高级使用的所有内容。

---

## 🚀 快速开始

### 新用户必读

1. **[用户使用手册](USER_MANUAL.md)** ⭐ 推荐首先阅读
   - 系统简介和功能介绍
   - 5分钟快速入门
   - 详细安装步骤
   - 功能使用指南
   - 常见问题解答

2. **[快速开始指南](../QUICKSTART.md)**
   - 最简化的入门流程
   - 一键启动脚本
   - 基本使用示例

---

## 📖 核心文档

### 系统文档

| 文档 | 描述 | 适用对象 |
|------|------|----------|
| [README.md](../README.md) | 项目总览和架构说明 | 所有用户 |
| [系统测试报告](SYSTEM_TEST_REPORT.md) | 完整的测试结果和性能指标 | 技术人员、管理者 |
| [系统集成文档](../analysis/SYSTEM_INTEGRATION.md) | 模块架构和集成说明 | 开发人员 |
| [项目进度报告](../PROJECT_PROGRESS_REPORT.md) | 项目完成情况 | 管理者 |

### 技术文档

| 文档 | 描述 | 适用对象 |
|------|------|----------|
| [API文档](API_DOCUMENTATION.md) | 完整的API使用说明 | 开发人员 |
| [部署指南](../DEPLOYMENT_GUIDE.md) | 生产环境部署步骤 | 运维人员 |
| [模型部署使用指南](../模型部署使用指南.md) | 模型训练和部署 | AI工程师 |
| [云端训练指南](../README_云端训练.md) | 云端GPU训练流程 | AI工程师 |

### 分析模块文档

| 文档 | 描述 | 适用对象 |
|------|------|----------|
| [碰撞原因分析](../analysis/README.md) | 原因分类体系和分析流程 | 安全主管 |
| [分类体系指南](../analysis/docs/taxonomy_guide.md) | 24类碰撞原因详解 | 安全主管 |
| [分析工作流程](../analysis/docs/analysis_workflow.md) | 端到端分析流程 | 技术人员 |

---

## 🎯 按角色查找文档

### 👨‍💼 管理者/决策者

**推荐阅读顺序**:
1. [README.md](../README.md) - 了解系统概况
2. [系统测试报告](SYSTEM_TEST_REPORT.md) - 查看性能指标
3. [项目进度报告](../PROJECT_PROGRESS_REPORT.md) - 了解完成情况
4. [成本分析报告](../COST_ANALYSIS_REPORT.md) - 评估投资回报

**关键指标**:
- ✅ 检测准确率: 100% (验证集)
- ✅ 实时性: 60-80 FPS (GPU)
- ✅ 支持24类碰撞原因分析
- ✅ 完整的端到端分析流程

### 👨‍🔧 系统管理员/运维人员

**推荐阅读顺序**:
1. [用户使用手册](USER_MANUAL.md) - 系统安装和配置
2. [部署指南](../DEPLOYMENT_GUIDE.md) - 生产环境部署
3. [云端部署指��](../CLOUD_DEPLOY_SIMPLE.md) - 云端部署
4. [边缘设备部署](EDGE_DEPLOYMENT_GUIDE.md) - Jetson等设备

**常用操作**:
- 系统安装和配置
- 日常维护和监控
- 故障排除和诊断
- 性能优化

### 👨‍💻 开发人员

**推荐阅读顺序**:
1. [API文档](API_DOCUMENTATION.md) - API接口说明
2. [系统集成文档](../analysis/SYSTEM_INTEGRATION.md) - 架构和模块
3. [模型架构分析](../analysis/model_architecture_analysis.md) - 模型设计
4. [集成指南](../INTEGRATION_GUIDE.md) - 系统集成

**开发资源**:
- Python SDK使用
- REST API调用
- 模块扩展开发
- 自定义训练

### 👨‍🔬 AI工程师/研究人员

**推荐阅读顺序**:
1. [模型评估报告](../MODEL_EVALUATION_REPORT.md) - 模型性能
2. [模型部署使用指南](../模型部署使用指南.md) - 训练和微调
3. [云端训练指南](../README_云端训练.md) - GPU训练
4. [预训练模型总结](../PRETRAINED_MODELS_SUMMARY.txt) - 模型选择

**技术细节**:
- R3D-18视频分类模型
- YOLOv8m目标检测
- 时序因果推理
- 多模态融合

### 🛡️ 安全主管

**推荐阅读顺序**:
1. [用户使用手册](USER_MANUAL.md) - 功能和使用
2. [碰撞原因分析](../analysis/README.md) - 原因分类
3. [分类体系指南](../analysis/docs/taxonomy_guide.md) - 24类原因
4. [数据收集指南](../DATA_COLLECTION_GUIDE.md) - 数据采集

**安全管理**:
- 碰撞检测和预警
- 原因分析和报告
- 风险评估
- 预防措施

---

## 📋 按主题查找文档

### 安装和部署

- [用户使用手册 - 安装部署](USER_MANUAL.md#安装部署)
- [快速开始指南](../QUICKSTART.md)
- [部署指南](../DEPLOYMENT_GUIDE.md)
- [云端部署](../CLOUD_DEPLOY_SIMPLE.md)
- [边缘设备部署](EDGE_DEPLOYMENT_GUIDE.md)
- [Jetson设置](JETSON_SETUP.md)

### 使用和操作

- [用户使用手册 - 功能使用](USER_MANUAL.md#功能使用)
- [模型部署使用指南](../模型部署使用指南.md)
- [实时检测脚本](../scripts/realtime_detection.py)
- [批量处理示例](USER_MANUAL.md#批量视频处理)

### 开发和集成

- [API文档](API_DOCUMENTATION.md)
- [系统集成文档](../analysis/SYSTEM_INTEGRATION.md)
- [集成指南](../INTEGRATION_GUIDE.md)
- [API接口说明](API.md)

### 训练和优化

- [训练指南](../TRAINING_GUIDE.md)
- [云端训练指南](../README_云端训练.md)
- [云端训练完整指令](../云端训练完整指令.md)
- [预训练模型快速入门](pretrained_models_quickstart.md)
- [预训练模型推荐](pretrained_video_models_recommendation.md)
- [微调指南](../预训练模型微调指南.md)

### 测试和评估

- [系统测试报告](SYSTEM_TEST_REPORT.md)
- [模型评估报告](../MODEL_EVALUATION_REPORT.md)
- [严格测试总结](../STRICT_TESTING_SUMMARY.md)
- [性能评估](PERFORMANCE_ESTIMATION.md)

### 数据和标注

- [数据收集指南](../DATA_COLLECTION_GUIDE.md)
- [数据集下载说明](../数据集下载说明.md)
- [DoTA数据集指南](../DoTA数据集下载指南.md)
- [自动标注](../auto_labeling/)

### 故障排除

- [用户使用手册 - 故障排除](USER_MANUAL.md#故障排除)
- [常见问题](FAQ.md)
- [云端部署修复指南](../云端部署修复指南.md)

---

## 🔧 工具和脚本

### 检测工具

| 脚本 | 功能 | 使用文档 |
|------|------|----------|
| `scripts/realtime_detection.py` | 实时视频检测 | [用户手册](USER_MANUAL.md#视频文件检测) |
| `scripts/finetune_with_pretrained.py` | 模型微调 | [模型部署指南](../模型部署使用指南.md) |
| `scripts/download_pretrained_models.py` | 下载预训练模型 | [预训练模型快速入门](pretrained_models_quickstart.md) |

### 训练工具

| 脚本 | 功能 | 使用文档 |
|------|------|----------|
| `analysis/train_end_to_end.py` | 端到端训练 | [系统集成文档](../analysis/SYSTEM_INTEGRATION.md) |
| `analysis/train_step_by_step.py` | 分步训练 | [分步骤训练指南](../分步骤训练指南.md) |

### 部署工具

| 脚本 | 功能 | 使用文档 |
|------|------|----------|
| `cloud_deploy.sh` | 云端部署 | [云端部署指南](../CLOUD_DEPLOY_SIMPLE.md) |
| `prepare_cloud_package.sh` | 打包云端训练 | [云端训练指南](../README_云端训练.md) |
| `打包云端训练.sh` | 打包脚本 | [云端训练快速指南](../云端训练快速指南.md) |

---

## 📊 报告和分析

### 项目报告

- [项目总结](../PROJECT_SUMMARY.md)
- [项目进度报告](../PROJECT_PROGRESS_REPORT.md)
- [项目完成报告](../analysis/PROJECT_COMPLETION_REPORT.md)
- [交付清单](../DELIVERY_CHECKLIST.md)

### 技术报告

- [系统测试报告](SYSTEM_TEST_REPORT.md)
- [模型评估报告](../MODEL_EVALUATION_REPORT.md)
- [模型架构分析](../analysis/model_architecture_analysis.md)
- [成本分析报告](../COST_ANALYSIS_REPORT.md)

### 测试报告

- [严格测试总结](../STRICT_TESTING_SUMMARY.md)
- [测试交付物索引](../TESTING_DELIVERABLES_INDEX.md)
- [预检查审计报告](../PRECHECK_AUDIT_REPORT.md)
- [预检查执行指南](../PRECHECK_EXECUTION_GUIDE.md)

---

## 🎓 学习路径

### 初学者路径 (1-2天)

1. 阅读 [README.md](../README.md) 了解系统
2. 跟随 [快速开始指南](../QUICKSTART.md) 运行第一个示例
3. 阅读 [用户使用手册](USER_MANUAL.md) 前3章
4. 尝试检测自己的视频

### 中级用户路径 (3-5天)

1. 深入学习 [API文档](API_DOCUMENTATION.md)
2. 了解 [碰撞原因分析](../analysis/README.md)
3. 学习 [部署指南](../DEPLOYMENT_GUIDE.md)
4. 尝试批量处理和API集成

### 高级用户路径 (1-2周)

1. 研究 [系统集成文档](../analysis/SYSTEM_INTEGRATION.md)
2. 学习 [模型训练](../TRAINING_GUIDE.md)
3. 了解 [云端训练](../README_云端训练.md)
4. 尝试模型微调和优化

### 专家路径 (持续学习)

1. 深入研究模型架构
2. 参与系统开发和扩展
3. 优化性能和准确率
4. 贡献代码和文档

---

## 🔄 文档更新

### 版本历史

| 版本 | 日期 | 更新内容 |
|------|------|----------|
| v1.0 | 2026-03-10 | 初始版本，完整文档体系 |

### 文档维护

- **维护者**: 文档专家团队
- **更新频率**: 随系统版本更新
- **反馈渠道**: GitHub Issues

---

## 📞 获取帮助

### 文档问题

如果您在文档中发现错误或有改进建议:
1. 提交 GitHub Issue
2. 发送邮件到 docs@example.com
3. 在用户社区讨论

### 技术支持

- **邮箱**: support@example.com
- **热线**: 400-XXX-XXXX
- **工作时间**: 周一至周五 9:00-18:00

### 社区资源

- **GitHub**: [项目主页]
- **论坛**: [用户论坛]
- **博客**: [技术博客]

---

## 📝 文档贡献

我们欢迎您为文档做出贡献！

### 如何贡献

1. Fork项目仓库
2. 创建文档分支
3. 编写或修改文档
4. 提交Pull Request

### 文档规范

- 使用Markdown格式
- 保持简洁清晰
- 提供实际示例
- 及时更新版本

---

## 🎯 快速链接

### 最常用文档

- 🚀 [快速开始](../QUICKSTART.md)
- 📖 [用户手册](USER_MANUAL.md)
- 🔧 [API文档](API_DOCUMENTATION.md)
- 📊 [测试报告](SYSTEM_TEST_REPORT.md)

### 最常见问题

- [如何安装系统？](USER_MANUAL.md#安装部署)
- [如何检测视频？](USER_MANUAL.md#视频文件检测)
- [如何提高准确率？](USER_MANUAL.md#q6-如何提高准确率)
- [如何集成API？](API_DOCUMENTATION.md#rest-api)

### 最新更新

- ✅ 系统测试报告 (2026-03-10)
- ✅ API文档 (2026-03-10)
- ✅ 用户使用手册 (2026-03-10)
- ✅ 文档索引 (2026-03-10)

---

**文档版本**: v1.0
**最后更新**: 2026-03-10
**维护者**: 文档专家团队

**感谢使用叉车碰撞检测系统！**
