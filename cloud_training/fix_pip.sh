#!/bin/bash
# 修复损坏的pip环境

echo "修复pip环境..."

# 方法1: 使用conda重新安装pip
echo "[1/3] 使用conda重新安装pip..."
conda install -y pip --force-reinstall

# 方法2: 如果conda失败，使用get-pip.py
if ! python -m pip --version &> /dev/null; then
    echo "[2/3] 下载get-pip.py..."
    wget -q https://bootstrap.pypa.io/get-pip.py -O /tmp/get-pip.py

    echo "[3/3] 重新安装pip..."
    python /tmp/get-pip.py --force-reinstall
    rm /tmp/get-pip.py
fi

# 验证pip
echo ""
echo "验证pip安装..."
python -m pip --version

echo ""
echo "✅ pip修复完成！"
