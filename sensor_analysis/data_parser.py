"""
IMU Sensor Data Parser for Forklift Collision Detection

Parses raw sensor data files containing accelerometer, gyroscope, and temperature readings.
Handles both ASCII and HEX-encoded formats with robust error handling for edge cases
like merged lines, missing brackets, garbled data, and partial records.
"""

import os
import re
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


@dataclass
class SensorSample:
    """Single sensor reading with timestamp and IMU data."""
    timestamp: datetime
    acc_x: float
    acc_y: float
    acc_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    temp: float

    def to_array(self) -> np.ndarray:
        """Return [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]."""
        return np.array([self.acc_x, self.acc_y, self.acc_z,
                         self.gyro_x, self.gyro_y, self.gyro_z])


class SensorDataParser:
    """Parse raw sensor data files from IMU sensor."""

    COLLISION_FILES = {
        '正碰.txt': 'front_collision',
        '正碰1.txt': 'front_collision',
        '正碰2.txt': 'front_collision',
        '正碰3.txt': 'front_collision',
        '倒车碰1.txt': 'reverse_collision',
        '倒车碰2.txt': 'reverse_collision',
        '倒车碰3.txt': 'reverse_collision',
        '倒车转弯碰1.txt': 'reverse_turn_collision',
        '倒车转弯碰2.txt': 'reverse_turn_collision',
        '涡蹭.txt': 'scrape_collision',
        '涡蹭2.txt': 'scrape_collision',
    }

    NORMAL_FILES = {
        '停车.txt': 'parking',
        '停车2.txt': 'parking',
        '加速.txt': 'acceleration',
        '减速.txt': 'deceleration',
        '转弯1.txt': 'turning',
        '转弯2.txt': 'turning',
        '倒车转弯.txt': 'reverse_turning',
        '颠簸路面.txt': 'bumpy_road',
    }

    # Regex patterns
    _TS_PATTERN = re.compile(
        r'\[?(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3})\]#\s*RECV\s+(ASCII|HEX)/(\d+)\s*<<<'
    )
    _ACC_PATTERN = re.compile(
        r'ACC\(m/s\^2\):\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)'
    )
    _GYR_PATTERN = re.compile(
        r'GYR\(dps\):\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)'
    )
    _TEMP_PATTERN = re.compile(
        r'TEMP\(Celsius\):\s*([-\d.]+)'
    )

    ACC_COLLISION_THRESHOLD = 2.0

    def __init__(self):
        self.scaler = StandardScaler()

    def _parse_timestamp(self, ts_str: str) -> datetime:
        return datetime.strptime(ts_str.strip(), '%Y-%m-%d %H:%M:%S.%f')

    def _decode_hex_payload(self, hex_str: str) -> str:
        """Decode space-separated hex bytes to ASCII text."""
        hex_str = hex_str.strip()
        if not hex_str:
            return ''
        try:
            byte_vals = hex_str.split()
            return bytes(int(b, 16) for b in byte_vals).decode('ascii', errors='replace')
        except (ValueError, UnicodeDecodeError):
            return ''

    def _is_sensor_hex_data(self, hex_str: str) -> bool:
        """Check if hex payload decodes to sensor data (ACC/GYR/TEMP)."""
        decoded = self._decode_hex_payload(hex_str)
        return 'ACC' in decoded or 'GYR' in decoded

    def _extract_samples_from_text(self, text: str, timestamp: datetime) -> List[SensorSample]:
        """Extract sensor samples from text, handling merged records."""
        samples = []
        # Split on ACC boundaries to handle merged lines
        parts = re.split(r'(?=ACC\(m/s\^2\):)', text)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            acc_m = self._ACC_PATTERN.search(part)
            gyr_m = self._GYR_PATTERN.search(part)
            if not acc_m or not gyr_m:
                continue
            temp_m = self._TEMP_PATTERN.search(part)
            try:
                samples.append(SensorSample(
                    timestamp=timestamp,
                    acc_x=float(acc_m.group(1)),
                    acc_y=float(acc_m.group(2)),
                    acc_z=float(acc_m.group(3)),
                    gyro_x=float(gyr_m.group(1)),
                    gyro_y=float(gyr_m.group(2)),
                    gyro_z=float(gyr_m.group(3)),
                    temp=float(temp_m.group(1)) if temp_m else 0.0,
                ))
            except (ValueError, IndexError):
                continue
        return samples

    def parse_file(self, filepath: str) -> Tuple[List[SensorSample], List[datetime]]:
        """Parse a single sensor data file.

        Returns:
            (list of SensorSample, list of collision timestamps from HEX markers)
        """
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        samples: List[SensorSample] = []
        collision_timestamps: List[datetime] = []

        lines = content.split('\n')
        i = 0
        while i < len(lines):
            line = lines[i]
            ts_match = self._TS_PATTERN.search(line)
            if not ts_match:
                i += 1
                continue

            timestamp = self._parse_timestamp(ts_match.group(1))
            recv_type = ts_match.group(2)

            # Collect payload lines until next RECV header
            payload_lines = []
            i += 1
            while i < len(lines):
                if self._TS_PATTERN.search(lines[i]):
                    break
                payload_lines.append(lines[i])
                i += 1

            payload = '\n'.join(payload_lines)

            if recv_type == 'ASCII':
                if 'ACC' in payload:
                    samples.extend(self._extract_samples_from_text(payload, timestamp))
            elif recv_type == 'HEX':
                hex_payload = payload.strip()
                if not hex_payload:
                    continue
                if self._is_sensor_hex_data(hex_payload):
                    decoded = self._decode_hex_payload(hex_payload)
                    samples.extend(self._extract_samples_from_text(decoded, timestamp))
                else:
                    # Collision marker
                    collision_timestamps.append(timestamp)

        samples.sort(key=lambda s: s.timestamp)
        return samples, collision_timestamps

    def extract_collision_timestamps(self, filepath: str) -> List[datetime]:
        """Extract HEX marker collision timestamps from a file."""
        _, collision_ts = self.parse_file(filepath)
        return collision_ts

    def parse_all_files(self, data_dir: str) -> Dict[str, dict]:
        """Parse all sensor data files in the directory.

        Returns:
            Dict mapping filename to {samples, collision_timestamps, category, is_collision_file}
        """
        results = {}
        all_files = {**self.COLLISION_FILES, **self.NORMAL_FILES}

        for filename, category in all_files.items():
            filepath = os.path.join(data_dir, filename)
            if not os.path.exists(filepath):
                print(f"Warning: {filename} not found, skipping")
                continue

            samples, collision_ts = self.parse_file(filepath)
            is_collision = filename in self.COLLISION_FILES

            # For collision files without HEX markers, detect via acceleration spike
            if is_collision and not collision_ts and samples:
                collision_ts = self._detect_collision_by_acc(samples)

            results[filename] = {
                'samples': samples,
                'collision_timestamps': collision_ts,
                'category': category,
                'is_collision_file': is_collision,
            }
            print(f"Parsed {filename}: {len(samples)} samples, "
                  f"{len(collision_ts)} collision markers, category={category}")

        return results

    def _detect_collision_by_acc(self, samples: List[SensorSample],
                                  threshold: float = None) -> List[datetime]:
        """Detect collision events from acceleration magnitude spikes.

        Used for collision files that lack explicit HEX markers.
        """
        if threshold is None:
            threshold = self.ACC_COLLISION_THRESHOLD
        if not samples:
            return []

        magnitudes = [
            np.sqrt(s.acc_x**2 + s.acc_y**2 + s.acc_z**2)
            for s in samples
        ]

        spike_indices = [i for i, m in enumerate(magnitudes) if m > threshold]
        if not spike_indices:
            # Fall back to relative threshold
            max_mag = max(magnitudes)
            if max_mag > 0.5:
                threshold = max_mag * 0.7
                spike_indices = [i for i, m in enumerate(magnitudes) if m > threshold]

        if not spike_indices:
            return []

        # Cluster nearby spikes (within ~1 second = 16 samples at 16Hz)
        clusters = []
        current_cluster = [spike_indices[0]]
        for idx in spike_indices[1:]:
            if idx - current_cluster[-1] <= 16:
                current_cluster.append(idx)
            else:
                clusters.append(current_cluster)
                current_cluster = [idx]
        clusters.append(current_cluster)

        # Take the peak of each cluster
        collision_ts = []
        for cluster in clusters:
            peak_idx = max(cluster, key=lambda i: magnitudes[i])
            collision_ts.append(samples[peak_idx].timestamp)

        return collision_ts

    def build_windows(self, samples: List[SensorSample],
                      window_size: int = 50,
                      step_size: int = 25) -> Tuple[np.ndarray, List[List[datetime]]]:
        """Create overlapping sliding windows.

        Returns:
            (windows array shape (n, window_size, 6), list of timestamp lists per window)
        """
        if len(samples) < window_size:
            return np.empty((0, window_size, 6)), []

        data = np.array([s.to_array() for s in samples])
        timestamps = [s.timestamp for s in samples]

        n_windows = (len(samples) - window_size) // step_size + 1
        windows = np.zeros((n_windows, window_size, 6))
        window_timestamps = []

        for i in range(n_windows):
            start = i * step_size
            end = start + window_size
            windows[i] = data[start:end]
            window_timestamps.append(timestamps[start:end])

        return windows, window_timestamps

    def label_windows(self, windows: np.ndarray,
                      window_timestamps: List[List[datetime]],
                      collision_times: List[datetime],
                      margin_sec: float = 0.5) -> np.ndarray:
        """Label windows: 1 if any sample is within margin_sec of a collision timestamp."""
        n_windows = len(window_timestamps)
        labels = np.zeros(n_windows, dtype=np.int32)

        if not collision_times:
            return labels

        for i, ts_list in enumerate(window_timestamps):
            for sample_ts in ts_list:
                for col_ts in collision_times:
                    if abs((sample_ts - col_ts).total_seconds()) <= margin_sec:
                        labels[i] = 1
                        break
                if labels[i] == 1:
                    break

        return labels

    def build_dataset(self, data_dir: str,
                      window_size: int = 50,
                      step_size: int = 25,
                      output_dir: Optional[str] = None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                 np.ndarray, np.ndarray, np.ndarray]:
        """Full pipeline: parse -> window -> label -> normalize -> split.

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      'processed_data')
        os.makedirs(output_dir, exist_ok=True)

        all_data = self.parse_all_files(data_dir)

        all_windows = []
        all_labels = []
        file_stats = {}

        for filename, info in all_data.items():
            samples = info['samples']
            collision_ts = info['collision_timestamps']
            is_collision = info['is_collision_file']

            if len(samples) < window_size:
                print(f"Skipping {filename}: only {len(samples)} samples (need {window_size})")
                continue

            windows, win_ts = self.build_windows(samples, window_size, step_size)
            if windows.shape[0] == 0:
                continue

            if is_collision and collision_ts:
                labels = self.label_windows(windows, win_ts, collision_ts)
            else:
                labels = np.zeros(windows.shape[0], dtype=np.int32)

            all_windows.append(windows)
            all_labels.append(labels)

            n_col = int(labels.sum())
            file_stats[filename] = {
                'n_samples': len(samples),
                'n_windows': len(labels),
                'n_collision_windows': n_col,
                'n_normal_windows': len(labels) - n_col,
                'collision_timestamps': [str(t) for t in collision_ts],
                'category': info['category'],
            }
            print(f"  {filename}: {len(labels)} windows "
                  f"({n_col} collision, {len(labels) - n_col} normal)")

        if not all_windows:
            raise ValueError("No valid data found. Check data directory.")

        X = np.concatenate(all_windows, axis=0)
        y = np.concatenate(all_labels, axis=0)

        print(f"\nTotal: {X.shape[0]} windows, "
              f"{int(y.sum())} collision, {int((y == 0).sum())} normal")

        # Normalize: fit scaler on flattened features
        n_win, win_sz, n_feat = X.shape
        X_flat = X.reshape(-1, n_feat)
        X_flat = self.scaler.fit_transform(X_flat)
        X = X_flat.reshape(n_win, win_sz, n_feat)

        # Stratified split: 70/15/15
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        # Class weights for imbalance
        class_counts = Counter(y_train)
        total = len(y_train)
        n_classes = len(class_counts)
        class_weights = {
            int(cls): total / (n_classes * count)
            for cls, count in class_counts.items()
        }

        print(f"\nSplit: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
        print(f"Class weights: {class_weights}")

        # Save arrays
        np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
        np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
        np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
        np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

        # Save metadata and scaler params
        metadata = {
            'window_size': window_size,
            'step_size': step_size,
            'n_features': n_feat,
            'feature_names': ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z'],
            'total_windows': int(X.shape[0]),
            'train_size': int(len(y_train)),
            'val_size': int(len(y_val)),
            'test_size': int(len(y_test)),
            'class_weights': class_weights,
            'scaler': {
                'mean': self.scaler.mean_.tolist(),
                'scale': self.scaler.scale_.tolist(),
                'var': self.scaler.var_.tolist(),
            },
            'file_stats': file_stats,
        }

        with open(os.path.join(output_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"\nSaved processed data to {output_dir}")
        return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_dir = os.path.join(project_root, '数据采集_extracted', '数据采集')

    if not os.path.isdir(data_dir):
        print(f"Data directory not found: {data_dir}")
        exit(1)

    parser = SensorDataParser()
    X_train, X_val, X_test, y_train, y_val, y_test = parser.build_dataset(data_dir)

    print(f"\nDataset shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape},   y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape},  y_test:  {y_test.shape}")
