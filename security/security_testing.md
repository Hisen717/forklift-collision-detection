# 安全扫描和渗透测试配置

## 1. 依赖漏洞扫描

### Python依赖扫描（Safety）

```bash
# 安装Safety
pip install safety

# 扫描依赖漏洞
safety check --json > security_report.json

# 持续集成配置
safety check --exit-code 1
```

### npm依赖扫描

```bash
# 前端依赖扫描
cd frontend
npm audit

# 自动修复
npm audit fix

# 生成报告
npm audit --json > npm_audit_report.json
```

## 2. 静态代码分析

### Bandit（Python安全扫描）

```bash
# 安装Bandit
pip install bandit

# 扫描后端代码
bandit -r backend/ -f json -o bandit_report.json

# 排除测试文件
bandit -r backend/ -x backend/tests/
```

### ESLint安全插件

```bash
# 安装ESLint安全插件
npm install --save-dev eslint-plugin-security

# 配置.eslintrc.json
{
  "plugins": ["security"],
  "extends": ["plugin:security/recommended"]
}

# 运行扫描
npm run lint
```

## 3. 容器镜像扫描

### Trivy扫描

```bash
# 安装Trivy
# Ubuntu/Debian
sudo apt-get install trivy

# 扫描Docker镜像
trivy image forklift-backend:latest
trivy image forklift-frontend:latest

# 生成报告
trivy image --format json --output trivy_report.json forklift-backend:latest
```

### Docker Bench Security

```bash
# 运行Docker安全基准测试
docker run --rm --net host --pid host --userns host --cap-add audit_control \
    -v /var/lib:/var/lib \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v /etc:/etc \
    docker/docker-bench-security
```

## 4. 渗透测试

### OWASP ZAP

```bash
# 使用Docker运行ZAP
docker run -t owasp/zap2docker-stable zap-baseline.py \
    -t http://localhost:8000 \
    -r zap_report.html

# 完整扫描
docker run -t owasp/zap2docker-stable zap-full-scan.py \
    -t http://localhost:8000 \
    -r zap_full_report.html
```

### Nikto Web扫描

```bash
# 安装Nikto
sudo apt-get install nikto

# 扫描Web应用
nikto -h http://localhost:8000 -output nikto_report.html -Format html
```

## 5. API安全测试

### OWASP API Security Top 10检查清单

- [ ] API1:2023 - Broken Object Level Authorization
  - 测试：尝试访问其他用户的资源
  - 防护：实施对象级权限检查

- [ ] API2:2023 - Broken Authentication
  - 测试：弱密码、JWT漏洞、会话管理
  - 防护：强密码策略、安全的JWT实现

- [ ] API3:2023 - Broken Object Property Level Authorization
  - 测试：批量赋值、敏感数据暴露
  - 防护：字段级权限控制

- [ ] API4:2023 - Unrestricted Resource Consumption
  - 测试：速率限制、资源耗尽
  - 防护：实施速率限制和资源配额

- [ ] API5:2023 - Broken Function Level Authorization
  - 测试：权限提升、未授权功能访问
  - 防护：RBAC实施

- [ ] API6:2023 - Unrestricted Access to Sensitive Business Flows
  - 测试：业务逻辑绕过
  - 防护：业务流程验证

- [ ] API7:2023 - Server Side Request Forgery
  - 测试：SSRF攻击
  - 防护：URL白名单、网络隔离

- [ ] API8:2023 - Security Misconfiguration
  - 测试：默认配置、调试模式
  - 防护：安全配置基线

- [ ] API9:2023 - Improper Inventory Management
  - 测试：未文档化的API、旧版本API
  - 防护：API版本管理、文档化

- [ ] API10:2023 - Unsafe Consumption of APIs
  - 测试：第三方API信任
  - 防护：验证第三方响应

## 6. 自动化安全测试

### GitHub Actions配置

```yaml
name: Security Scan

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]
  schedule:
    - cron: '0 0 * * 0'  # 每周日运行

jobs:
  security-scan:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v3

    - name: Python依赖扫描
      run: |
        pip install safety
        safety check --json > safety_report.json

    - name: Bandit代码扫描
      run: |
        pip install bandit
        bandit -r backend/ -f json -o bandit_report.json

    - name: Trivy镜像扫描
      uses: aquasecurity/trivy-action@master
      with:
        image-ref: 'forklift-backend:latest'
        format: 'sarif'
        output: 'trivy-results.sarif'

    - name: 上传扫描结果
      uses: github/codeql-action/upload-sarif@v2
      with:
        sarif_file: 'trivy-results.sarif'
```

## 7. 渗透测试计划

### 测试范围
- Web应用（前端）
- REST API（后端）
- 视频流服务
- 数据库
- 网络基础设施

### 测试方法
1. **信息收集**
   - 端口扫描
   - 服务识别
   - 技术栈分析

2. **漏洞扫描**
   - 自动化扫描工具
   - 已知漏洞检查

3. **手动测试**
   - 认证绕过
   - 权限提升
   - 注入攻击
   - XSS/CSRF
   - 业务逻辑漏洞

4. **报告**
   - 漏洞详情
   - 风险评级
   - 修复建议
   - 复测结果

### 测试频率
- 重大更新前：完整渗透测试
- 每季度：自动化扫描
- 每月：依赖漏洞扫描
- 持续：CI/CD集成扫描

## 8. 漏洞响应流程

1. **发现阶段**
   - 自动扫描发现
   - 安全研究员报告
   - 用户反馈

2. **评估阶段**
   - 漏洞验证
   - 影响范围评估
   - 风险等级评定

3. **修复阶段**
   - 紧急修复（高危）
   - 计划修复（中低危）
   - 代码审查
   - 测试验证

4. **发布阶段**
   - 安全补丁发布
   - 用户通知
   - 文档更新

5. **复盘阶段**
   - 根因分析
   - 流程改进
   - 知识库更新

## 9. 安全测试工具清单

| 工具 | 用途 | 频率 |
|------|------|------|
| Safety | Python依赖扫描 | 每次构建 |
| Bandit | Python代码扫描 | 每次提交 |
| npm audit | npm依赖扫描 | 每次构建 |
| Trivy | 容器镜像扫描 | 每次构建 |
| OWASP ZAP | Web应用扫描 | 每周 |
| Nikto | Web服务器扫描 | 每月 |
| Nmap | 端口扫描 | 每月 |
| Burp Suite | 手动渗透测试 | 每季度 |

## 10. 合规性检查

- [ ] 定期安全扫描已配置
- [ ] 漏洞响应流程已建立
- [ ] 渗透测试计划已制定
- [ ] 安全测试结果已归档
- [ ] 修复措施已跟踪
