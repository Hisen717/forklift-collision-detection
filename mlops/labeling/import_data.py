"""
数据导入工具 - 将视频和图像导入Label Studio
"""
import os
import json
import argparse
from pathlib import Path
from typing import List, Dict
import requests
from datetime import datetime


class LabelStudioImporter:
    def __init__(self, label_studio_url: str = "http://localhost:8080", api_key: str = None):
        self.url = label_studio_url
        self.api_key = api_key or os.getenv("LABEL_STUDIO_API_KEY")
        self.headers = {"Authorization": f"Token {self.api_key}"}

    def create_project(self, project_name: str, config_path: str) -> int:
        """创建新的标注项目"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        response = requests.post(
            f"{self.url}/api/projects",
            headers=self.headers,
            json={
                "title": project_name,
                "label_config": config["label_config"],
                "description": config.get("description", "")
            }
        )
        response.raise_for_status()
        project_id = response.json()["id"]
        print(f"创建项目成功: {project_name} (ID: {project_id})")
        return project_id

    def import_videos(self, project_id: int, video_dir: str,
                     metadata: Dict = None) -> List[int]:
        """导入视频文件到项目"""
        video_dir = Path(video_dir)
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        video_files = [f for f in video_dir.rglob('*')
                      if f.suffix.lower() in video_extensions]

        tasks = []
        for video_file in video_files:
            task = {
                "data": {
                    "video": f"/data/local-files/?d={video_file.relative_to(video_dir)}"
                },
                "meta": {
                    "filename": video_file.name,
                    "import_date": datetime.now().isoformat(),
                    **(metadata or {})
                }
            }
            tasks.append(task)

        # 批量导入
        response = requests.post(
            f"{self.url}/api/projects/{project_id}/import",
            headers=self.headers,
            json=tasks
        )
        response.raise_for_status()
        task_ids = response.json()["task_ids"]
        print(f"成功导入 {len(task_ids)} 个视频")
        return task_ids

    def import_images(self, project_id: int, image_dir: str,
                     metadata: Dict = None) -> List[int]:
        """导入图像文件到项目"""
        image_dir = Path(image_dir)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = [f for f in image_dir.rglob('*')
                      if f.suffix.lower() in image_extensions]

        tasks = []
        for image_file in image_files:
            task = {
                "data": {
                    "image": f"/data/local-files/?d={image_file.relative_to(image_dir)}"
                },
                "meta": {
                    "filename": image_file.name,
                    "import_date": datetime.now().isoformat(),
                    **(metadata or {})
                }
            }
            tasks.append(task)

        response = requests.post(
            f"{self.url}/api/projects/{project_id}/import",
            headers=self.headers,
            json=tasks
        )
        response.raise_for_status()
        task_ids = response.json()["task_ids"]
        print(f"成功导入 {len(task_ids)} 张图像")
        return task_ids


def main():
    parser = argparse.ArgumentParser(description="导入数据到Label Studio")
    parser.add_argument("--source", required=True, help="数据源目录")
    parser.add_argument("--type", choices=["video", "image"], default="video",
                       help="数据类型")
    parser.add_argument("--project-id", type=int, help="现有项目ID")
    parser.add_argument("--project-name", help="新项目名称")
    parser.add_argument("--config", default="config/project_config.json",
                       help="项目配置文件")
    parser.add_argument("--url", default="http://localhost:8080",
                       help="Label Studio URL")
    parser.add_argument("--api-key", help="API密钥")

    args = parser.parse_args()

    importer = LabelStudioImporter(args.url, args.api_key)

    # 创建或使用现有项目
    if args.project_id:
        project_id = args.project_id
    else:
        if not args.project_name:
            args.project_name = f"叉车检测_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        project_id = importer.create_project(args.project_name, args.config)

    # 导入数据
    if args.type == "video":
        importer.import_videos(project_id, args.source)
    else:
        importer.import_images(project_id, args.source)


if __name__ == "__main__":
    main()
