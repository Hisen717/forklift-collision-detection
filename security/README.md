# 系统安全与合规设计

本目录包含叉车碰撞检测系统的安全和合规相关组件。

## 目录结构

```
security/
├── encryption/          # 加密工具
│   ├── video_encryption.py    # 视频数据AES-256加密
│   └── tls_config.py          # TLS/SSL配置
├── privacy/            # 隐私保护
│   └── face_blurring.py       # 人脸模糊化和数据脱敏
├── audit/              # 审计日志
│   └── audit_logger.py        # 访问和操作审计
├── compliance/         # 合规文档
│   ├── GDPR_checklist.md      # GDPR合规检查清单
│   └── PIPL_checklist.md      # 个人信息保护法检查清单
├── backup/             # 备份和灾难恢复
│   ├── backup_database.sh     # 数据库备份脚本
│   ├── backup_videos.sh       # 视频文件备份脚本
│   └── restore.sh             # 灾难恢复脚本
└── security_testing.md # 安全扫描和渗透测试配置
```

## 核心功能

### 1. 加密传输和存储

#### 视频数据加密（AES-256）
```python
from security.encryption import VideoEncryption

# 初始化加密器
encryptor = VideoEncryption()

# 加密视频文件
iv = encryptor.encrypt_file('input.mp4', 'encrypted.mp4')

# 解密视频文件
encryptor.decrypt_file('encrypted.mp4', 'decrypted.mp4', iv)
```

#### TLS配置
```python
from security.encryption import TLSConfig

# 创建SSL上下文
context = TLSConfig.create_ssl_context(
    certfile='cert.pem',
    keyfile='key.pem'
)

# 生成自签名证书（开发环境）
TLSConfig.generate_self_signed_cert(
    output_dir='./certs',
    domain='localhost'
)
```

### 2. 隐私保护

#### 人脸模糊化
```python
from security.privacy import FaceBlurring

# 初始化人脸检测器
blur = FaceBlurring(detection_model='haarcascade')

# 处理视频文件
blur.process_video(
    input_path='original.mp4',
    output_path='blurred.mp4',
    blur_type='gaussian'
)
```

#### 数据脱敏
```python
from security.privacy import DataMasking

# 手机号脱敏
masked_phone = DataMasking.mask_phone('13812345678')  # 138****5678

# 邮箱脱敏
masked_email = DataMasking.mask_email('user@example.com')  # u***r@example.com
```

### 3. 审计日志

```python
from security.audit import audit_logger, AuditEventType

# 记录登录事件
audit_logger.log_login(
    user_id=1,
    username='admin',
    ip_address='192.168.1.100',
    success=True
)

# 记录API访问
audit_logger.log_api_access(
    user_id=1,
    username='admin',
    ip_address='192.168.1.100',
    endpoint='/api/v1/videos',
    method='GET',
    status_code=200
)

# 记录视频访问
audit_logger.log_video_access(
    user_id=1,
    username='admin',
    video_id='video_123',
    action='view'
)
```

### 4. API认证和授权

#### OAuth2.0 + JWT
```python
from backend.app.core.security import create_access_token

# 创建访问令牌
token = create_access_token(data={"sub": str(user.id)})
```

#### API Key认证
```python
from backend.app.core.security import generate_api_key

# 生成API密钥
api_key, hashed_key = generate_api_key()
# 保存hashed_key到数据库
```

#### RBAC权限控制
```python
from fastapi import Depends
from backend.app.core.security import require_permission, Permission

@app.get("/api/v1/users")
async def list_users(
    current_user = Depends(require_permission(Permission.USER_READ))
):
    # 只有具有USER_READ权限的用户可以访问
    pass
```

### 5. 备份和灾难恢复

#### 数据库备份
```bash
# 设置环境变量
export DB_TYPE=postgresql
export DB_HOST=localhost
export DB_NAME=forklift_db
export DB_USER=postgres
export DB_PASSWORD=your_password
export BACKUP_DIR=/var/backups/forklift
export RETENTION_DAYS=30

# 执行备份
bash security/backup/backup_database.sh
```

#### 视频文件备份
```bash
# 设置环境变量
export VIDEO_DIR=/var/data/videos
export BACKUP_DIR=/var/backups/videos
export RETENTION_DAYS=90
export INCREMENTAL=true

# 执行备份
bash security/backup/backup_videos.sh
```

#### 灾难恢复
```bash
# 恢复数据库
bash security/backup/restore.sh \
    --type database \
    --file /var/backups/forklift/db_backup_20260303.sql.gz

# 恢复视频文件
bash security/backup/restore.sh \
    --type videos \
    --file /var/backups/videos/videos_backup_20260303.tar.gz \
    --destination /var/data/videos
```

## 合规性

### GDPR合规
详见 [GDPR合规检查清单](compliance/GDPR_checklist.md)

关键措施：
- ✅ 传输加密（TLS 1.3）
- ✅ 存储加密（AES-256）
- ✅ 人脸模糊化
- ✅ 审计日志
- ✅ 数据脱敏
- ⏳ 用户权利实现（访问、删除、可携带）
- ⏳ 隐私政策
- ⏳ DPO指定

### 个人信息保护法（PIPL）合规
详见 [PIPL合规检查清单](compliance/PIPL_checklist.md)

关键措施：
- ✅ 个人信息加密
- ✅ 生物识别信息（人脸）模糊化
- ✅ 访问控制（RBAC）
- ✅ 审计日志
- ⏳ 用户同意机制
- ⏳ 个人权利实现API
- ⏳ 安全事件应急预案
- ⏳ 跨境传输评估

## 安全测试

详见 [安全扫描和渗透测试配置](security_testing.md)

### 自动化扫描
- Python依赖扫描：Safety
- 代码安全扫描：Bandit
- 容器镜像扫描：Trivy
- Web应用扫描：OWASP ZAP

### 手动测试
- 渗透测试：每季度
- 安全审计：每半年
- 合规审查：每年

## 安全最佳实践

1. **最小权限原则**
   - 用户只能访问必要的资源
   - 使用RBAC进行细粒度权限控制

2. **纵深防御**
   - 多层安全措施
   - 传输加密 + 存储加密 + 访问控制

3. **审计和监控**
   - 记录所有敏感操作
   - 定期审查审计日志
   - 异常行为告警

4. **数据最小化**
   - 只收集必要的数据
   - 定期清理过期数据
   - 人脸模糊化处理

5. **安全开发**
   - 代码审查
   - 自动化安全扫描
   - 依赖漏洞管理

6. **事件响应**
   - 建立应急预案
   - 定期演练
   - 快速响应机制

## 依赖项

```bash
# Python依赖
pip install cryptography  # 加密
pip install opencv-python  # 人脸检测
pip install passlib[bcrypt]  # 密码哈希
pip install python-jose[cryptography]  # JWT
pip install safety  # 依赖扫描
pip install bandit  # 代码扫描

# 系统工具
apt-get install trivy  # 容器扫描
apt-get install nikto  # Web扫描
```

## 配置

### 环境变量
```bash
# JWT配置
SECRET_KEY=your-secret-key-here
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
REFRESH_TOKEN_EXPIRE_DAYS=7

# 加密密钥
VIDEO_ENCRYPTION_KEY=base64-encoded-key

# 审计日志
AUDIT_LOG_DIR=/var/log/forklift/audit

# 备份配置
BACKUP_DIR=/var/backups/forklift
RETENTION_DAYS=30
S3_BUCKET=forklift-backups  # 可选
```

## 联系方式

安全问题请联系：
- 安全团队：security@example.com
- 数据保护官（DPO）：dpo@example.com

## 许可证

本项目遵循 MIT 许可证。
