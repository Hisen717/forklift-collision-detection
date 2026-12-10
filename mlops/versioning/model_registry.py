"""
模型版本管理 - MLflow模型注册和部署
"""
import argparse
from typing import Optional, Dict, List
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from datetime import datetime
import yaml


class ModelVersionManager:
    """模型版本管理器"""

    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    def register_model(self, model_path: str, model_name: str,
                      version: str, metadata: Optional[Dict] = None) -> ModelVersion:
        """注册新模型版本"""
        # 记录模型
        with mlflow.start_run(run_name=f"register_{model_name}_{version}"):
            mlflow.log_param("model_version", version)
            mlflow.log_param("registration_time", datetime.now().isoformat())

            if metadata:
                for key, value in metadata.items():
                    mlflow.log_param(f"metadata_{key}", value)

            # 记录模型
            model_uri = mlflow.pytorch.log_model(
                model_path,
                "model",
                registered_model_name=model_name
            ).model_uri

        # 获取最新版本
        latest_versions = self.client.get_latest_versions(model_name)
        latest_version = latest_versions[0] if latest_versions else None

        print(f"模型已注册: {model_name} 版本 {latest_version.version}")
        return latest_version

    def promote_model(self, model_name: str, version: str, stage: str):
        """提升模型到指定阶段

        Args:
            model_name: 模型名称
            version: 版本号
            stage: 阶段 (Staging, Production, Archived)
        """
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
            archive_existing_versions=True
        )
        print(f"模型 {model_name} 版本 {version} 已提升到 {stage}")

    def get_production_model(self, model_name: str) -> Optional[ModelVersion]:
        """获取生产环境模型"""
        versions = self.client.get_latest_versions(model_name, stages=["Production"])
        return versions[0] if versions else None

    def compare_models(self, model_name: str, version1: str, version2: str) -> Dict:
        """比较两个模型版本"""
        mv1 = self.client.get_model_version(model_name, version1)
        mv2 = self.client.get_model_version(model_name, version2)

        # 获取运行信息
        run1 = self.client.get_run(mv1.run_id)
        run2 = self.client.get_run(mv2.run_id)

        comparison = {
            'version1'                'version': version1,
                'stage': mv1.current_stage,
                'metrics': run1.data.metrics,
                'params': run1.data.params
            },
            'version2': {
                'version': version2,
                'stage': mv2.current_stage,
                'metrics': run2.data.metrics,
                'params': run2.data.params
            }
        }

        return comparison

    def list_models(self, model_name: Optional[str] = None) -> List[Dict]:
        """列出所有模型或指定模型的版本"""
        if model_name:
            versions = self.client.search_model_versions(f"name='{model_name}'")
        else:
            versions = self.client.search_model_versions("")

        models = []
        for version in versions:
            models.append({
                'name': version.name,
                'version': version.version,
                'stage': version.current_stage,
                'run_id': version.run_id,
                'creation_time': version.creation_timestamp
            })

        return models

    def delete_model_version(self, model_name: str, version: str):
        """删除模型版本"""
        self.client.delete_model_version(model_name, version)
        print(f"已删除模型 {model_name} 版本 {version}")

    def add_model_alias(self, model_name: str, version: str, alias: str):
        """为模型版本添加别名"""
        self.client.set_registered_model_alias(model_name, alias, version)
        print(f"已为模型 {model_name} 版本 {version} 添加别名: {alias}")

    def get_model_by_alias(self, model_name: str, alias: str) -> Optional[ModelVersion]:
        """通过别名获取模型"""
        try:
            version = self.client.get_model_version_by_alias(model_name, alias)
            return version
        except Exception as e:
            print(f"未找到别名 {alias}: {e}")
            return None

    def create_ab_test(self, model_name: str, version_a: str, version_b: str,
                      traffic_split: float = 0.5) -> Dict:
        """创建A/B测试配置

        Args:
            model_name: 模型名称
            version_a: A版本
            version_b: B版本
            traffic_split: A版本流量比例 (0-1)
        """
        ab_config = {
            'model_name': model_name,
            'version_a': version_a,
            'version_b': version_b,
            'traffic_split': traffic_split,
            'start_time': datetime.now().isoformat(),
            'status': 'active'
        }

        # 保存配置
        config_path = f"ab_tests/{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(ab_config, f)

        print(f"A/B测试配置已创建: {config_path}")
        return ab_config


def main():
    parser = argparse.ArgumentParser(description="模型版本管理")
    parser.add_argument("--action", required=True,
                       choices=["register", "promote", "list", "compare", "delete", "ab-test"],
                       help="操作类型")
    parser.add_argument("--model-name", help="模型名称")
    parser.add_argument("--model-path", help="模型文件路径")
    parser.add_argument("--version", help="版本号")
    parser.add_argument("--version2", help="第二个版本号（用于比较）")
    parser.add_argument("--stage", choices=["Staging", "Production", "Archived"],
                       help="模型阶段")
    parser.add_argument("--traffic-split", type=float, default=0.5,
                       help="A/B测试流量分配")
    parser.add_argument("--tracking-uri", default="http://localhost:5000",
                       help="MLflow tracking URI")

    args = parser.parse_args()

    manager = ModelVersionManager(args.tracking_uri)

    if args.action == "register":
        if not args.model_path or not args.model_name or not args.version:
            print("错误: 注册模型需要 --model-path, --model-name 和 --version")
            return
        manager.register_model(args.model_path, args.model_name, args.version)

    elif args.action == "promote":
        if not args.model_name or not args.version or not args.stage:
            print("错误: 提升模型需要 --model-name, --version 和 --stage")
            return
        manager.promote_model(args.model_name, args.version, args.stage)

    elif args.action == "list":
        models = manager.list_models(args.model_name)
        for model in models:
            print(f"{model['name']} v{model['version']} - {model['stage']}")

    elif args.action == "compare":
        if not args.model_name or not args.version or not args.version2:
            print("错误: 比较模型需要 --model-name, --version 和 --version2")
            return
        comparison = manager.compare_models(args.model_name, args.version, args.version2)
        print(yaml.dump(comparison, default_flow_style=False))

    elif args.action == "delete":
        if not args.model_name or not args.version:
            print("错误: 删除模型需要 --model-name 和 --version")
            return
        manager.delete_model_version(args.model_name, args.version)

    elif args.action == "ab-test":
        if not args.model_name or not args.version or not args.version2:
            print("错误: 创建A/B测试需要 --model-name, --version 和 --version2")
            return
        manager.create_ab_test(args.model_name, args.version, args.version2,
                              args.traffic_split)


if __name__ == "__main__":
    main()
