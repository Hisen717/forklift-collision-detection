# OTA更新机制文档

## 1. 概述

OTA (Over-The-Air) 更新机制允许远程更新边缘设备的软件，无需物理接触设备。

## 2. 更新流程

```
┌─────────────┐
│  云端平台   │
│  发布更新   │
└──────┬──────┘
       │
       ↓
┌─────────────────────────────────────┐
│  边缘设备定期检查更新 (每小时)      │
└──────┬──────────────────────────────┘
       │
       ↓
┌─────────────────────────────────────┐
│  发现新版本                          │
│  - 版本号对比                        │
│  - 下载更新包                        │
│  - 验证校验和                        │
└──────┬──────────────────────────────┘
       │
       ↓
┌─────────────────────────────────────┐
│  安装更新                            │
│  1. 备份当前版本                     │
│  2. 解压更新包                       │
│  3. 执行更新脚本                     │
│  4. 重启服务                         │
└──────┬──────────────────────────────┘
       │
       ├─ 成功 ──→ 报告成功
       │
       └─ 失败 ──→ 自动回滚
```

## 3. 更新包格式

### 3.1 目录结构

```
update-v1.2.0.tar.gz
├── VERSION                 # 版本号
├── CHANGELOG.md           # 更新日志
├── app/                   # 应用代码
│   ├── cache/
│   ├── sync/
│   ├── device-manager/
│   └── main.py
├── models/                # 模型文件（可选）
│   └── yolov8n_int8.trt
├── config/                # 配置文件（可选）
│   └── inference.yaml
└── scripts/
    └── post-update.sh     # 更新后脚本
```

### 3.2 VERSION文件

```
1.2.0
```

### 3.3 CHANGELOG.md

```markdown
# v1.2.0 (2024-03-15)

## 新功能
- 支持多摄像头并行推理
- 新增姿态检测功能

## 改进
- 优化内存使用，降低20%
- 提升推理速度15%

## 修复
- 修复网络断开时的崩溃问题
- 修复视频缓存清理bug
```

## 4. 云端API

### 4.1 检查更新

**请求**:
```http
GET /api/devices/{device_id}/updates?current_version=1.1.0
X-API-Key: your-api-key
```

**响应**:
```json
{
  "update_available": true,
  "version": "1.2.0",
  "release_date": "2024-03-15T10:00:00Z",
  "download_url": "https://cdn.example.com/updates/update-v1.2.0.tar.gz",
  "checksum": "sha256:abc123...",
  "size_bytes": 52428800,
  "changelog": "...",
  "mandatory": false,
  "min_battery_percent": 30
}
```

### 4.2 报告更新状态

**请求**:
```http
POST /api/devices/{device_id}/updates/status
X-API-Key: your-api-key
Content-Type: application/json

{
  "version": "1.2.0",
  "status": "success",
  "installed_at": "2024-03-15T11:30:00Z",
  "error_message": null
}
```

## 5. 边缘设备实现

### 5.1 自动更新服务

```python
from device_manager.device_manager import DeviceManager, OTAUpdateManager

# 初始化
device_mgr = DeviceManager(config)
ota_mgr = OTAUpdateManager(device_mgr)

# 启动自动更新循环
import threading
update_thread = threading.Thread(
    target=ota_mgr.auto_update_loop,
    daemon=True
)
update_thread.start()
```

### 5.2 手动触发更新

```python
# 检查更新
update_info = device_mgr.check_for_updates()

if update_info:
    print(f"New version available: {update_info['version']}")

    # 下载更新
    update_file = device_mgr.download_update(update_info)

    if update_file:
        # 安装更新
        success = device_mgr.install_update(update_file)

        if success:
            print("Update installed successfully")
        else:
            print("Update failed, rolled back")
```

## 6. 安全机制

### 6.1 校验和验证

所有更新包必须通过SHA256校验：

```python
def verify_checksum(file_path, expected_checksum):
    sha256_hash = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            sha256_hash.update(chunk)

    actual_checksum = sha256_hash.hexdigest()
    return actual_checksum == expected_checksum
```

### 6.2 自动备份

更新前自动备份当前版本：

```bash
cp -r /opt/forklift-detection /opt/forklift-detection-backup
```

### 6.3 自动回滚

更新失败时自动回滚：

```bash
rm -rf /opt/forklift-detection
mv /opt/forklift-detection-backup /opt/forklift-detection
systemctl restart forklift-detection
```

### 6.4 签名验证（可选）

对于高安全要求场景，可添加数字签名验证：

```python
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.serialization import load_pem_public_key

def verify_signature(file_path, signature, public_key_pem):
    public_key = load_pem_public_key(public_key_pem.encode())

    with open(file_path, 'rb') as f:
        file_data = f.read()

    try:
        public_key.verify(
            signature,
            file_data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )
        return True
    except:
        return False
```

## 7. 更新策略

### 7.1 强制更新

对于安全补丁等关键更新，可设置为强制：

```json
{
  "mandatory": true,
  "deadline": "2024-03-20T00:00:00Z"
}
```

设备将在截止日期前自动安装。

### 7.2 分阶段发布

逐步推送更新，降低风险：

- **阶段1**: 10%设备 (测试组)
- **阶段2**: 50%设备 (观察期)
- **阶段3**: 100%设备 (全量)

### 7.3 时间窗口

仅在低峰时段更新：

```yaml
update_window:
  start_hour: 2   # 凌晨2点
  end_hour: 5     # 凌晨5点
  timezone: "Asia/Shanghai"
```

## 8. 监控与日志

### 8.1 更新日志

```
/opt/forklift-detection/logs/ota-update.log
```

示例：
```
2024-03-15 11:00:00 [INFO] Checking for updates...
2024-03-15 11:00:05 [INFO] Update available: v1.2.0
2024-03-15 11:00:10 [INFO] Downloading update: 50.0MB
2024-03-15 11:05:30 [INFO] Download complete, verifying checksum...
2024-03-15 11:05:35 [INFO] Checksum verified
2024-03-15 11:05:40 [INFO] Backing up current version...
2024-03-15 11:06:00 [INFO] Installing update...
2024-03-15 11:06:30 [INFO] Running post-update script...
2024-03-15 11:06:45 [INFO] Restarting service...
2024-03-15 11:07:00 [INFO] Update completed successfully
```

### 8.2 云端监控

云端平台可实时监控更新进度：

```
设备总数: 100
已更新: 85
更新中: 10
失败: 3
待更新: 2
```

## 9. 故障处理

### 9.1 下载失败

- 自动重试3次
- 使用断点续传
- 切换备用CDN

### 9.2 安装失败

- 自动回滚到备份版本
- 记录错误日志
- 上报云端

### 9.3 回滚失败

- 进入安全模式
- 发送告警通知
- 等待人工介入

## 10. 最佳实践

### 10.1 更新前检查

```python
def pre_update_check():
    checks = {
        'disk_space': check_disk_space(min_gb=2),
        'network': check_network_connectivity(),
        'battery': check_battery_level(min_percent=30),
        'no_active_alerts': check_no_critical_alerts()
    }

    return all(checks.values())
```

### 10.2 灰度发布

先在少量设备上测试：

```python
# 云端控制
if device_id in test_group:
    return latest_version
else:
    return stable_version
```

### 10.3 版本回退

保留最近3个版本的备份：

```bash
/opt/forklift-detection-backup-v1.2.0/
/opt/forklift-detection-backup-v1.1.0/
/opt/forklift-detection-backup-v1.0.0/
```

## 11. 命令行工具

### 11.1 检查更新

```bash
sudo /opt/forklift-detection/scripts/ota-check.sh
```

### 11.2 手动更新

```bash
sudo /opt/forklift-detection/scripts/ota-update.sh
```

### 11.3 回滚版本

```bash
sudo /opt/forklift-detection/scripts/ota-rollback.sh v1.1.0
```

## 12. 测试

### 12.1 模拟更新

```bash
# 创建测试更新包
cd /tmp
mkdir -p update-test/app
echo "1.2.0-test" > update-test/VERSION
tar -czf update-test.tar.gz update-test/

# 手动安装
python3 -c "
from device_manager.device_manager import DeviceManager
dm = DeviceManager(config)
dm.install_update('/tmp/update-test.tar.gz')
"
```

### 12.2 测试回滚

```bash
# 触发失败场景
sudo systemctl stop forklift-detection
sudo rm /opt/forklift-detection/app/main.py

# 观察自动回滚
sudo journalctl -u forklift-detection -f
```

## 13. 参考资源

- [AWS IoT OTA Updates](https://docs.aws.amazon.com/iot/latest/developerguide/ota-updates.html)
- [Mender OTA Update](https://mender.io/)
- [Balena OS Updates](https://www.balena.io/docs/learn/deploy/deployment/)
