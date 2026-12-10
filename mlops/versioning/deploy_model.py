"""
模型部署工具 - 将模型部署到生产环境
"""
import argparse
import os
from pathlib import Path
from typing import Optional
import mlflow
from mlflow.tracking import MlflowClient
import yaml
import requests


class ModelDeployer:
    """模型部署器"""

    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    def deploy_to_production(self, model_name: str, version: str,
                            deployment_config: Optional[dict] = None):
        """部署模型到生产环境"""
        # 获取模型版本
        model_version = self.client.get_model_version(model_name, version)

        # 下载模型
        model_uri = f"models:/{model_name}/{version}"
        local_path = mlflow.artifacts.download_artifacts(model_uri)

        print(f"模型已下载到: {local_path}")

        # 提升到生产阶段
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True
        )

        # 生成部署配置
        deploy_config = {
            'model_name': model_name,
            'version': version,
            'model_path': local_path,
            'deployment_time': model_version.creation_timestamp,
            'run_id': model_version.run_id,
            **(deployment_config or {})
        }

        # 保存部署配置
        config_path = Path('deployments') / f"{model_name}_v{version}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(deploy_config, f)

        print(f"部署配置已保存: {config_path}")
        return deploy_config

    def rollback(self, model_name: str, target_version: str):
        """回滚到指定版本"""
        print(f"回滚模型 {model_name} 到版本 {target_version}")

        # 提升目标版本到生产
        self.client.transition_model_version_stage(
            name=model_name,
            version=target_version,
            stage="Production",
            archive_existing_versions=True
        )

        print(f"回滚完成: {model_name} v{target_version} 现在是生产版本")

    def health_check(self, endpoint: str) -> bool:
        """检查部署的模型服务健康状态"""
        try:
            response = requests.get(f"{endpoint}/health", timeout=5)
            return response.status_code == 200
        except Exception as e:
            print(f"健康检查失败: {e}")
            return False

    def canary_deploy(self, model_name: str, new_version: str,
                     canary_percentage: int = 10):
        """金丝雀部署

        Args:
            model_name: 模型名称
            new_version: 新版本号
            canary_percentage: 金丝雀流量百分比
        """
        # 获取当前生产版本
        prod_versions = self.client.get_latest_versions(model_name, stages=["Production"])
        current_version = prod_versions[0].version if prod_versions else None

        canary_config = {
            'model_name': model_name,
            'current_version': current_version,
            'canary_version': new_version,
            'canary_percentage': canary_percentage,
            'status': 'active'
        }

        # 保存金丝雀配置
        config_path = Path('deployments/canary') / f"{model_name}_canary.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(canary_config, f)

        print(f"金丝雀部署配置已创建: {config_path}")
        print(f"当前版本: {current_version}, 金丝雀版本: {new_version} ({canary_percentage}%)")

        return canary_config

    def blue_green_deploy(self, model_name: str, new_version: str):
        """蓝绿部署"""
        # 获取当前生产版本（蓝）
        prod_versions = self.client.get_latest_versions(model_name, stages=["Production"])
        blue_version = prod_versions[0].version if prod_versions else None

        # 新版本作为绿环境
        green_version = new_version

        bg_config = {
            'model_name': model_name,
            'blue_version': blue_version,
            'green_version': green_version,
            'active': 'blue',  # 当前活跃环境
            'status': 'ready_to_switch'
        }

        config_path = Path('deployments/blue_green') / f"{model_name}_bg.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(bg_config, f)

        print(f"蓝绿部署配置已创建: {config_path}")
        print(f"蓝环境: v{blue_version}, 绿环境: v{green_version}")

        return bg_config

    def switch_blue_green(self, model_name: str):
        """切换蓝绿环境"""
        config_path = Path('deployments/blue_green') / f"{model_name}_bg.yaml"

        if not config_path.exists():
            print("错误: 未找到蓝绿部署配置")
            return

        with open(config_path, 'r') as f:
            bg_config = yaml.safe_load(f)

        # 切换活跃环境
        current_active = bg_config['active']
        new_active = 'green' if current_active == 'blue' else 'blue'

        # 提升新活跃版本到生产
        new_version = bg_config[f'{new_active}_version']
        self.client.transition_model_version_stage(
            name=model_name,
            version=new_version,
            stage="Production",
            archive_existing_versions=True
        )

        # 更新配置
        bg_config['active'] = new_active
        with open(config_path, 'w') as f:
            yaml.dump(bg_config, f)

        print(f"已切换到 {new_active} 环境 (版本 {new_version})")


def main():
    parser = argparse.ArgumentParser(description="模型部署工具")
    parser.add_argument("--action", required=True,
                       choices=["deploy", "rollback", "canary", "blue-green", "switch"],
                       help="部署操作")
    parser.add_argument("--model-name", required=True, help="模型名称")
    parser.add_argument("--version", help="模型版本")
    parser.add_argument("--canary-percentage", type=int, default=10,
                       help="金丝雀流量百分比")
    parser.add_argument("--tracking-uri", default="http://localhost:5000",
                       help="MLflow tracking URI")

    args = parser.parse_args()

    deployer = ModelDeployer(args.tracking_uri)

    if args.action == "deploy":
        if not args.version:
            print("错误: 部署需要 --version")
            return
        deployer.deploy_to_production(args.model_name, args.version)

    elif args.action == "rollback":
        if not args.version:
            print("错误: 回滚需要 --version")
            return
        deployer.rollback(args.model_name, args.version)

    elif args.action == "canary":
        if not args.version:
            print("错误: 金丝雀部署需要 --version")
            return
        deployer.canary_deploy(args.model_name, args.version, args.canary_percentage)

    elif args.action == "blue-green":
        if not args.version:
            print("错误: 蓝绿部署需要 --version")
            return
        deployer.blue_green_deploy(args.model_name, args.version)

    elif args.action == "switch":
        deployer.switch_blue_green(args.model_name)


if __name__ == "__main__":
    main()
