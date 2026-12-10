@echo off
REM 自动标注快速启动脚本 (Windows)

echo ==========================================
echo 叉车碰撞检测 - 自动标注系统
echo ==========================================
echo.

REM 检查Python环境
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python环境
    pause
    exit /b 1
)

REM 安装依赖
echo 步骤1: 安装依赖包...
pip install -r requirements.txt

if errorlevel 1 (
    echo 错误: 依赖安装失败
    pause
    exit /b 1
)

echo √ 依赖安装完成
echo.

REM 设置路径
set RAW_IMAGE_DIR=%1
if "%RAW_IMAGE_DIR%"=="" set RAW_IMAGE_DIR=..\raw_images

set OUTPUT_DIR=%2
if "%OUTPUT_DIR%"=="" set OUTPUT_DIR=..\auto_labeling_output

echo 步骤2: 配置参数
echo   原始图像目录: %RAW_IMAGE_DIR%
echo   输出目录: %OUTPUT_DIR%
echo.

REM 检查图像目录
if not exist "%RAW_IMAGE_DIR%" (
    echo 警告: 图像目录不存在，创建示例目录...
    mkdir "%RAW_IMAGE_DIR%"
    echo 请将原始图像放入: %RAW_IMAGE_DIR%
    echo.
)

REM 询问是否使用集成标注
set /p use_ensemble="是否使用多模型集成标注？(提高质量但速度较慢) [y/N]: "

set ENSEMBLE_FLAG=
if /i "%use_ensemble%"=="y" (
    set ENSEMBLE_FLAG=--use_ensemble
    echo √ 将使用多模型集成标注
) else (
    echo √ 将使用单模型标注
)

echo.
echo 步骤3: 开始自动标注流程...
echo ==========================================
echo.

REM 运行主流程
python main_pipeline.py --image_dir "%RAW_IMAGE_DIR%" --output_dir "%OUTPUT_DIR%" %ENSEMBLE_FLAG% --conf 0.7

if errorlevel 1 (
    echo.
    echo × 自动标注失败，请检查错误信息
    pause
    exit /b 1
)

echo.
echo ==========================================
echo √ 自动标注完成！
echo ==========================================
echo.
echo 输出文件位置:
echo   - 数据集: %OUTPUT_DIR%\datasets\
echo   - 质量报告: %OUTPUT_DIR%\quality_reports\
echo   - 碰撞场景: %OUTPUT_DIR%\collision_jsons\
echo.
echo 下一步:
echo   1. 查看质量报告: type %OUTPUT_DIR%\quality_reports\quality_report.txt
echo   2. 开始模型训练: 使用 %OUTPUT_DIR%\datasets\data.yaml
echo.
pause
