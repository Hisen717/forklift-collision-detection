"""
人脸模糊化工具
用于视频中的隐私保护
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional


class FaceBlurring:
    """人脸模糊化处理"""

    def __init__(self, detection_model: str = 'haarcascade'):
        """
        初始化人脸检测器
        :param detection_model: 检测模型类型 ('haarcascade' 或 'dnn')
        """
        self.detection_model = detection_model

        if detection_model == 'haarcascade':
            # 使用OpenCV的Haar级联分类器
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        elif detection_model == 'dnn':
            # 使用DNN模型（更准确但更慢）
            self.net = cv2.dnn.readNetFromCaffe(
                'deploy.prototxt',
                'res10_300x300_ssd_iter_140000.caffemodel'
            )

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        检测图像中的人脸
        :param frame: 输入图像
        :return: 人脸位置列表 [(x, y, w, h), ...]
        """
        if self.detection_model == 'haarcascade':
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            return faces.tolist() if len(faces) > 0 else []

        elif self.detection_model == 'dnn':
            h, w = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0)
            )
            self.net.setInput(blob)
            detections = self.net.forward()

            faces = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.5:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    x, y, x2, y2 = box.astype("int")
                    faces.append((x, y, x2 - x, y2 - y))

            return faces

        return []

    def blur_faces(
        self,
        frame: np.ndarray,
        blur_type: str = 'gaussian',
        blur_strength: int = 51
    ) -> np.ndarray:
        """
        模糊图像中的人脸
        :param frame: 输入图像
        :param blur_type: 模糊类型 ('gaussian', 'pixelate', 'black')
        :param blur_strength: 模糊强度
        :return: 处理后的图像
        """
        faces = self.detect_faces(frame)
        result = frame.copy()

        for (x, y, w, h) in faces:
            # 提取人脸区域
            face_region = result[y:y+h, x:x+w]

            if blur_type == 'gaussian':
                # 高斯模糊
                blurred = cv2.GaussianBlur(face_region, (blur_strength, blur_strength), 0)
            elif blur_type == 'pixelate':
                # 像素化
                temp = cv2.resize(face_region, (10, 10), interpolation=cv2.INTER_LINEAR)
                blurred = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
            elif blur_type == 'black':
                # 黑色遮挡
                blurred = np.zeros_like(face_region)
            else:
                blurred = face_region

            # 替换人脸区域
            result[y:y+h, x:x+w] = blurred

        return result

    def process_video(
        self,
        input_path: str,
        output_path: str,
        blur_type: str = 'gaussian',
        blur_strength: int = 51
    ):
        """
        处理视频文件，模糊所有人脸
        :param input_path: 输入视频路径
        :param output_path: 输出视频路径
        :param blur_type: 模糊类型
        :param blur_strength: 模糊强度
        """
        cap = cv2.VideoCapture(input_path)

        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # 创建视频写入器
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 模糊人脸
            processed_frame = self.blur_faces(frame, blur_type, blur_strength)
            out.write(processed_frame)

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"已处理 {frame_count} 帧")

        cap.release()
        out.release()
        print(f"视频处理完成: {output_path}")


class DataMasking:
    """数据脱敏工具"""

    @staticmethod
    def mask_phone(phone: str) -> str:
        """手机号脱敏"""
        if len(phone) >= 11:
            return phone[:3] + '****' + phone[-4:]
        return phone

    @staticmethod
    def mask_email(email: str) -> str:
        """邮箱脱敏"""
        if '@' in email:
            parts = email.split('@')
            username = parts[0]
            if len(username) > 2:
                masked_username = username[0] + '***' + username[-1]
            else:
                masked_username = '***'
            return masked_username + '@' + parts[1]
        return email

    @staticmethod
    def mask_id_card(id_card: str) -> str:
        """身份证号脱敏"""
        if len(id_card) >= 18:
            return id_card[:6] + '********' + id_card[-4:]
        return id_card

    @staticmethod
    def mask_name(name: str) -> str:
        """姓名脱敏"""
        if len(name) <= 1:
            return '*'
        elif len(name) == 2:
            return name[0] + '*'
        else:
            return name[0] + '*' * (len(name) - 2) + name[-1]
