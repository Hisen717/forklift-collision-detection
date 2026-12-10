"""
数据自动化收集与标注模块
禁止手工标注，所有数据通过自动化方式获取
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import json
import yaml


class AutoDataCollector:
    """自动数据收集器"""

    def __init__(self, output_dir: str = "auto_collected_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.sources = {
            'youtube': self.output_dir / 'youtube',
            'bilibili': self.output_dir / 'bilibili',
            'public_datasets': self.output_dir / 'public_datasets',
            'synthetic': self.output_dir / 'synthetic',
        }

        for source_dir in self.sources.values():
            source_dir.mkdir(exist_ok=True)

    def collect_youtube_videos(self, keywords: List[str], max_videos: int = 100):
        """
        从YouTube爬取仓库叉车视频

        Args:
            keywords: 搜索关键词列表
            max_videos: 最大视频数量
        """
        print(f"\n[YouTube数据收集]")
        print(f"关键词: {keywords}")
        print(f"目标数量: {max_videos}")

        # 使用yt-dlp下载视频
        commands = []
        for keyword in keywords:
            cmd = f"""
            yt-dlp \
                --format "best[height<=720]" \
                --output "{self.sources['youtube']}/%(title)s.%(ext)s" \
                --max-downloads {max_videos // len(keywords)} \
                "ytsearch{max_videos // len(keywords)}:{keyword}"
            """
            commands.append(cmd)

        print("\n执行命令:")
        for cmd in commands:
            print(cmd.strip())

        print("\n⚠️  请手动执行上述命令，或使用以下Python代码:")
        print("""
import subprocess
for cmd in commands:
    subprocess.run(cmd, shell=True)
        """)

        return {
            'source': 'youtube',
            'keywords': keywords,
            'output_dir': str(self.sources['youtube']),
            'commands': commands,
        }

    def collect_bilibili_videos(self, keywords: List[str], max_videos: int = 50):
        """
        从B站爬取仓库叉车视频

        Args:
            keywords: 搜索关键词列表
            max_videos: 最大视频数量
        """
        print(f"\n[B站数据收集]")
        print(f"关键词: {keywords}")
        print(f"目标数量: {max_videos}")

        # 使用you-get或BBDown下载
        commands = []
        for keyword in keywords:
            cmd = f"""
            # 方法1: 使用you-get
            you-get --output-dir {self.sources['bilibili']} "https://search.bilibili.com/all?keyword={keyword}"

            # 方法2: 使用BBDown (需要先搜索获取BV号)
            # BBDown -d {self.sources['bilibili']} BV1xxxxxxxxx
            """
            commands.append(cmd)

        print("\n执行命令:")
        for cmd in commands:
            print(cmd.strip())

        return {
            'source': 'bilibili',
            'keywords': keywords,
            'output_dir': str(self.sources['bilibili']),
            'commands': commands,
        }

    def download_public_datasets(self):
        """
        下载公开数据集

        推荐数据集:
        1. COCO (person, truck, car)
        2. Open Images (forklift, warehouse)
        3. AI City Challenge (vehicle tracking)
        4. UAVDT (vehicle detection)
        """
        print(f"\n[公开��据集下载]")

        datasets = {
            'coco': {
                'url': 'http://images.cocodataset.org/zips/train2017.zip',
                'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip',
                'classes': ['person', 'truck', 'car'],
            },
            'open_images': {
                'url': 'https://storage.googleapis.com/openimages/web/download.html',
                'classes': ['Forklift', 'Warehouse', 'Person', 'Vehicle'],
                'tool': 'oidv6',  # pip install oidv6
            },
        }

        commands = []

        # COCO数据集
        commands.append(f"""
# 下载COCO数据集
cd {self.sources['public_datasets']}
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip train2017.zip
unzip annotations_trainval2017.zip

# 过滤相关类别 (person, truck, car)
python filter_coco.py --classes person truck car
        """)

        # Open Images数据集
        commands.append(f"""
# 下载Open Images数据集
pip install oidv6
cd {self.sources['public_datasets']}
oidv6 downloader --dataset {self.sources['public_datasets']}/open_images \
    --classes Forklift Warehouse Person Vehicle \
    --type_csv train \
    --limit 5000
        """)

        print("\n执行命令:")
        for cmd in commands:
            print(cmd.strip())

        return {
            'source': 'public_datasets',
            'datasets': datasets,
            'output_dir': str(self.sources['public_datasets']),
            'commands': commands,
        }

    def generate_synthetic_data(self, num_images: int = 1000):
        """
        生成合成数据

        方法:
        1. 使用Blender生成3D仓库场景
        2. 使用Unity + Perception包生成合成数据
        3. 使用图像合成技术 (背景替换、目标粘贴)
        """
        print(f"\n[合成数据生成]")
        print(f"目标数量: {num_images}")

        methods = {
            'blender': """
# 使用Blender生成合成数据
# 1. 下载仓库3D模型
# 2. 编写Blender Python脚本
# 3. 批量渲染不同视角和光照

python blender_render.py \
    --scenes warehouse_01 warehouse_02 \
    --num_images {num_images} \
    --output {self.sources['synthetic']}/blender
            """,
            'unity': """
# 使用Unity Perception生成合成数据
# 1. 安装Unity + Perception包
# 2. 导入仓库场景和叉车模型
# 3. 配置随机化参数
# 4. 运行生成

# 参考: https://github.com/Unity-Technologies/com.unity.perception
            """,
            'image_synthesis': """
# 使用图像合成技术
# 1. 收集背景图像 (仓库场景)
# 2. 收集前景图像 (叉车、人员)
# 3. 随机组合并生成标注

python synthesize_images.py \
    --backgrounds {self.sources['synthetic']}/backgrounds \
    --foregrounds {self.sources['synthetic']}/foregrounds \
    --num_images {num_images} \
    --output {self.sources['synthetic']}/synthesized
            """,
        }

        print("\n可用方法:")
        for method, cmd in methods.items():
            print(f"\n{method}:")
            print(cmd.strip())

        return {
            'source': 'synthetic',
            'methods': methods,
            'output_dir': str(self.sources['synthetic']),
            'num_images': num_images,
        }


class AutoAnnotator:
    """自动标注器"""

    def __init__(self, model_path: str = "yolov8n.pt"):
        self.model_path = model_path

    def auto_annotate_with_pretrained(self, image_dir: str, output_dir: str,
                                     conf_threshold: float = 0.25):
        """
        使用预训练模型自动标注

        Args:
            image_dir: 图像目录
            output_dir: 输出标注目录
            conf_threshold: 置信度阈值
        """
        print(f"\n[自动标注 - 预训练模型]")
        print(f"模型: {self.model_path}")
        print(f"图像目录: {image_dir}")
        print(f"输出目录: {output_dir}")

        script = f"""
from ultralytics import YOLO
from pathlib import Path

# 加载预训练模型
model = YOLO('{self.model_path}')

# 批量预测
image_dir = Path('{image_dir}')
output_dir = Path('{output_dir}')
output_dir.mkdir(exist_ok=True)

for img_path in image_dir.glob('*.jpg'):
    results = model.predict(img_path, conf={conf_threshold})

    # 保存YOLO格式标注
    label_path = output_dir / f"{{img_path.stem}}.txt"
    with open(label_path, 'w') as f:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            x, y, w, h = box.xywhn[0].tolist()
            f.write(f"{{cls}} {{x}} {{y}} {{w}} {{h}}\\n")

    print(f"已标注: {{img_path.name}}")

print("自动标注完成！")
        """

        print("\n执行脚本:")
        print(script)

        return {
            'method': 'pretrained_model',
            'model': self.model_path,
            'image_dir': image_dir,
            'output_dir': output_dir,
            'script': script,
        }

    def auto_annotate_with_sam(self, image_dir: str, output_dir: str):
        """
        使用SAM (Segment Anything Model) 自动标注

        Args:
            image_dir: 图像目录
            output_dir: 输出标注目录
        """
        print(f"\n[自动标注 - SAM模型]")
        print(f"图像目录: {image_dir}")
        print(f"输出目录: {output_dir}")

        script = f"""
# 安装依赖
pip install segment-anything

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import cv2
from pathlib import Path

# 加载SAM模型
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
mask_generator = SamAutomaticMaskGenerator(sam)

# 批量生成mask
image_dir = Path('{image_dir}')
output_dir = Path('{output_dir}')
output_dir.mkdir(exist_ok=True)

for img_path in image_dir.glob('*.jpg'):
    image = cv2.imread(str(img_path))
    masks = mask_generator.generate(image)

    # 转换为YOLO格式
    # (需要进一步处理，将mask转为bbox)

    print(f"已标注: {{img_path.name}}")
        """

        print("\n执行脚本:")
        print(script)

        return {
            'method': 'sam',
            'image_dir': image_dir,
            'output_dir': output_dir,
            'script': script,
        }

    def semi_supervised_labeling(self, labeled_dir: str, unlabeled_dir: str,
                                 output_dir: str, iterations: int = 3):
        """
        半监督标注 (伪标签)

        Args:
            labeled_dir: 已标注数据目录
            unlabeled_dir: 未标注数据目录
            output_dir: 输出目录
            iterations: 迭代次数
        """
        print(f"\n[半监督标注]")
        print(f"已标注数据: {labeled_dir}")
        print(f"未标注数据: {unlabeled_dir}")
        print(f"迭代次数: {iterations}")

        script = f"""
from ultralytics import YOLO

# 第一轮：使用已标注数据训练
model = YOLO('yolov8n.pt')
model.train(data='{labeled_dir}/data.yaml', epochs=50)

# 迭代伪标签
for i in range({iterations}):
    print(f"迭代 {{i+1}}/{iterations}")

    # 预测未标注数据
    results = model.predict('{unlabeled_dir}', conf=0.5)

    # 保存高置信度预测作为伪标签
    # (筛选conf > 0.8的预测)

    # 合并已标注数据和伪标签数据
    # 重新训练模型
    model.train(data='combined_data.yaml', epochs=30)

print("半监督标注完成！")
        """

        print("\n执行脚本:")
        print(script)

        return {
            'method': 'semi_supervised',
            'labeled_dir': labeled_dir,
            'unlabeled_dir': unlabeled_dir,
            'output_dir': output_dir,
            'iterations': iterations,
            'script': script,
        }


def main():
    """主函数 - 生成数据收集和标注指南"""

    print("=" * 80)
    print("叉车碰撞检测 - 自动化数据收集与标注系统")
    print("=" * 80)

    # 初始化收集器
    collector = AutoDataCollector(output_dir="auto_collected_data")

    # 1. YouTube视频收集
    youtube_config = collector.collect_youtube_videos(
        keywords=[
            "forklift warehouse",
            "forklift operation",
            "warehouse safety",
            "forklift accident",
            "warehouse logistics",
        ],
        max_videos=100
    )

    # 2. B站视频收集
    bilibili_config = collector.collect_bilibili_videos(
        keywords=[
            "叉车仓库",
            "叉车操作",
            "仓库物流",
            "叉车安全",
        ],
        max_videos=50
    )

    # 3. 公开数据集下载
    dataset_config = collector.download_public_datasets()

    # 4. 合成数据生成
    synthetic_config = collector.generate_synthetic_data(num_images=1000)

    # 初始化标注器
    annotator = AutoAnnotator(model_path="yolov8n.pt")

    # 5. 自动标注
    annotation_configs = []

    # 使用预训练模型标注
    annotation_configs.append(
        annotator.auto_annotate_with_pretrained(
            image_dir="auto_collected_data/youtube/frames",
            output_dir="auto_collected_data/youtube/labels",
            conf_threshold=0.25
        )
    )

    # 使用SAM标注
    annotation_configs.append(
        annotator.auto_annotate_with_sam(
            image_dir="auto_collected_data/bilibili/frames",
            output_dir="auto_collected_data/bilibili/labels"
        )
    )

    # 半监督标注
    annotation_configs.append(
        annotator.semi_supervised_labeling(
            labeled_dir="auto_collected_data/labeled",
            unlabeled_dir="auto_collected_data/unlabeled",
            output_dir="auto_collected_data/semi_supervised",
            iterations=3
        )
    )

    # 保存配置
    config = {
        'data_collection': {
            'youtube': youtube_config,
            'bilibili': bilibili_config,
            'public_datasets': dataset_config,
            'synthetic': synthetic_config,
        },
        'auto_annotation': annotation_configs,
    }

    config_file = "auto_data_config.json"
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 配置已保存到: {config_file}")
    print("\n下一步:")
    print("1. 执行数据收集命令")
    print("2. 提取视频帧")
    print("3. 运行自动标注脚本")
    print("4. 合并数据集并开始训练")


if __name__ == '__main__':
    main()
