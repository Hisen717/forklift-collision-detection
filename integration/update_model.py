"""
Model Update Script
Updates the vision service with newly trained model weights
Supports hot-reload and ONNX export
"""

import os
import sys
import shutil
import logging
from pathlib import Path
from typing import Optional
import torch
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelUpdater:
    """Handles model weight updates and format conversions"""

    def __init__(self, project_root: str = None):
        self.project_root = Path(project_root or os.getcwd())
        self.vision_dir = self.project_root / "vision"
        self.weights_dir = self.vision_dir / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)

    def update_detector_weights(
        self,
        new_weights_path: str,
        backup: bool = True
    ) -> bool:
        """
        Update object detector weights with atomic operation

        Args:
            new_weights_path: Path to new weights file
            backup: Whether to backup old weights

        Returns:
            Success status
        """
        try:
            new_weights = Path(new_weights_path)
            if not new_weights.exists():
                logger.error(f"Weights file not found: {new_weights_path}")
                return False

            # Validate weights
            if not self._validate_weights(new_weights):
                logger.error("Weights validation failed")
                return False

            # Target path
            target_path = self.weights_dir / "detector_best.pt"

            # Backup existing weights
            if backup and target_path.exists():
                backup_path = self.weights_dir / "detector_backup.pt"
                try:
                    shutil.copy2(target_path, backup_path)
                    logger.info(f"Backed up existing weights to {backup_path}")
                except Exception as e:
                    logger.error(f"Backup failed: {e}")
                    return False

            # Atomic update: copy to temp file, then rename
            temp_path = self.weights_dir / "detector_best.pt.tmp"
            try:
                # Copy to temporary file
                shutil.copy2(new_weights, temp_path)
                logger.info(f"Copied new weights to temporary file: {temp_path}")

                # Atomic rename (replaces target if exists)
                temp_path.replace(target_path)
                logger.info(f"✅ Atomically updated detector weights: {target_path}")

            except Exception as e:
                # Clean up temp file on failure
                if temp_path.exists():
                    temp_path.unlink()
                logger.error(f"Failed to update weights: {e}")
                return False

            # Update config
            self._update_config("detector", str(target_path))

            return True

        except Exception as e:
            logger.exception(f"Failed to update weights: {e}")
            return False

    def rollback_weights(self) -> bool:
        """
        Rollback to backup weights

        Returns:
            Success status
        """
        try:
            target_path = self.weights_dir / "detector_best.pt"
            backup_path = self.weights_dir / "detector_backup.pt"

            if not backup_path.exists():
                logger.error("No backup weights found")
                return False

            # Atomic rollback
            temp_path = self.weights_dir / "detector_best.pt.tmp"
            shutil.copy2(backup_path, temp_path)
            temp_path.replace(target_path)

            logger.info(f"✅ Rolled back to backup weights: {target_path}")

            # Update config
            self._update_config("detector", str(target_path))

            return True

        except Exception as e:
            logger.exception(f"Failed to rollback weights: {e}")
            return False

    def _validate_weights(self, weights_path: Path) -> bool:
        """Validate model weights"""
        try:
            # Try loading with YOLO
            model = YOLO(str(weights_path))
            logger.info(f"Weights validated: {weights_path.name}")
            return True
        except Exception as e:
            logger.error(f"Weights validation error: {e}")
            return False

    def _update_config(self, model_type: str, weights_path: str):
        """Update model config file with version tracking"""
        import yaml
        from datetime import datetime

        config_path = self.vision_dir / "configs" / "model_config.yaml"

        # Ensure config directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)

        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
        else:
            config = {}

        # Update weights path with metadata
        if model_type == "detector":
            if "detection" not in config:
                config["detection"] = {}

            # Store previous version in history
            if "weights_path" in config["detection"]:
                if "history" not in config["detection"]:
                    config["detection"]["history"] = []
                config["detection"]["history"].append({
                    "weights_path": config["detection"]["weights_path"],
                    "updated_at": config["detection"].get("updated_at", "unknown"),
                    "version": config["detection"].get("version", "unknown")
                })

            # Update current version
            config["detection"]["weights_path"] = weights_path
            config["detection"]["updated_at"] = datetime.now().isoformat()

            # Auto-increment version
            current_version = config["detection"].get("version", "v1.0.0")
            if current_version.startswith("v"):
                try:
                    major, minor, patch = current_version[1:].split(".")
                    new_version = f"v{major}.{minor}.{int(patch) + 1}"
                except:
                    new_version = "v1.0.1"
            else:
                new_version = "v1.0.1"

            config["detection"]["version"] = new_version
            logger.info(f"Model version: {current_version} → {new_version}")

        # Save config atomically
        temp_config_path = config_path.with_suffix('.yaml.tmp')
        with open(temp_config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        temp_config_path.replace(config_path)

        logger.info(f"Updated config: {config_path}")

    def export_to_onnx(
        self,
        weights_path: str,
        output_path: Optional[str] = None,
        imgsz: int = 640
    ) -> Optional[str]:
        """
        Export model to ONNX format

        Args:
            weights_path: Path to PyTorch weights
            output_path: Output ONNX path
            imgsz: Input image size

        Returns:
            Path to exported ONNX model
        """
        try:
            model = YOLO(weights_path)

            if output_path is None:
                output_path = str(Path(weights_path).with_suffix('.onnx'))

            # Export to ONNX
            model.export(format='onnx', imgsz=imgsz)
            logger.info(f"Exported to ONNX: {output_path}")

            return output_path

        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return None

    def hot_reload_service(self):
        """Trigger hot reload of vision service"""
        # TODO: Implement service reload mechanism
        # Could use file watcher, signal, or API endpoint
        logger.info("Hot reload triggered (not implemented)")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Update model weights")
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Update command
    update_parser = subparsers.add_parser('update', help='Update model weights')
    update_parser.add_argument("weights", help="Path to new weights file")
    update_parser.add_argument("--no-backup", action="store_true", help="Skip backup")
    update_parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX")
    update_parser.add_argument("--project-root", help="Project root directory")

    # Rollback command
    rollback_parser = subparsers.add_parser('rollback', help='Rollback to backup weights')
    rollback_parser.add_argument("--project-root", help="Project root directory")

    args = parser.parse_args()

    updater = ModelUpdater(args.project_root)

    if args.command == 'update':
        # Update weights
        success = updater.update_detector_weights(
            args.weights,
            backup=not args.no_backup
        )

        if not success:
            logger.error("❌ Model update failed")
            sys.exit(1)

        # Export to ONNX if requested
        if args.export_onnx:
            onnx_path = updater.export_to_onnx(args.weights)
            if onnx_path:
                logger.info(f"✅ ONNX export successful: {onnx_path}")
            else:
                logger.warning("⚠️  ONNX export failed")

        logger.info("✅ Model update completed successfully")

    elif args.command == 'rollback':
        # Rollback to backup
        success = updater.rollback_weights()

        if not success:
            logger.error("❌ Rollback failed")
            sys.exit(1)

        logger.info("✅ Rollback completed successfully")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
