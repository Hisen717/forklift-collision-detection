#!/bin/bash
# 数据上传脚本 - 上传数据集到智川云

set -e

# 配置
LOCAL_DATA_DIR="./data"  # 本地数据目录
REMOTE_HOST="your-zhichuan-instance"  # 智川云实例地址
REMOTE_USER="root"  # 远程用户
REMOTE_DIR="~/forklift-training/data"  # 远程数据目录

echo "=========================================="
echo "上传数据集到智川云"
echo "=========================================="

# 检查本地数据目录
if [ ! -d "$LOCAL_DATA_DIR" ]; then
    echo "错误: 本地数据目录不存在: $LOCAL_DATA_DIR"
    exit 1
fi

# 显示数据集信息
echo "本地数据目录: $LOCAL_DATA_DIR"
echo "数据集大小:"
du -sh "$LOCAL_DATA_DIR"
echo ""

# 压缩数据集
echo "[1/4] 压缩数据集..."
tar -czf forklift_dataset.tar.gz -C "$LOCAL_DATA_DIR" .
echo "压缩完成: forklift_dataset.tar.gz"
ls -lh forklift_dataset.tar.gz
echo ""

# 计算校验和
echo "[2/4] 计算文件校验和..."
md5sum forklift_dataset.tar.gz > forklift_dataset.tar.gz.md5
echo "MD5校验和: $(cat forklift_dataset.tar.gz.md5)"
echo ""

# 上传到智川云
echo "[3/4] 上传到智川云..."
echo "目标: $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR"
echo ""

# 使用rsync上传（支持断点续传）
rsync -avz --progress \
    forklift_dataset.tar.gz \
    forklift_dataset.tar.gz.md5 \
    "$REMOTE_USER@$REMOTE_HOST:~/"

# 在远程验证并解压
echo ""
echo "[4/4] 在远程验证并解压..."
ssh "$REMOTE_USER@$REMOTE_HOST" << 'EOF'
    # 验证文件完整性
    echo "验证文件完整性..."
    cd ~
    if md5sum -c forklift_dataset.tar.gz.md5; then
        echo "✅ 文件完整性验证通过"
    else
        echo "❌ 错误: 文件损坏，请重新上传"
        exit 1
    fi

    # 解压数据集
    echo "解压数据集..."
    mkdir -p ~/forklift-training/data
    cd ~/forklift-training/data
    tar -xzf ~/forklift_dataset.tar.gz

    # 清理压缩文件
    rm ~/forklift_dataset.tar.gz ~/forklift_dataset.tar.gz.md5

    echo "数据集解压完成"
    echo "数据集结构:"
    if command -v tree &> /dev/null; then
        tree -L 2 .
    else
        ls -lh
    fi
EOF

# 清理本地压缩文件
rm forklift_dataset.tar.gz forklift_dataset.tar.gz.md5

echo ""
echo "=========================================="
echo "✅ 数据上传完成！"
echo "=========================================="
echo ""
echo "下一步:"
echo "1. SSH登录: ssh $REMOTE_USER@$REMOTE_HOST"
echo "2. 检查数据: ls ~/forklift-training/data/"
echo "3. 开始训练: cd ~/forklift-training && python train.py"
echo ""
