from locust import HttpUser, task, between
import random
import json

class CollisionDetectionUser(HttpUser):
    """Load test for collision detection system"""
    wait_time = between(1, 3)

    @task(3)
    def detect_objects(self):
        """Simulate object detection requests"""
        # Simulate image upload
        files = {"file": ("test.jpg", b"fake_image_data", "image/jpeg")}
        self.client.post("/api/detect", files=files)

    @task(2)
    def get_alerts(self):
        """Simulate fetching alerts"""
        self.client.get("/api/alerts")

    @task(1)
    def get_statistics(self):
        """Simulate fetching statistics"""
        self.client.get("/api/statistics")

    def on_start(self):
        """Called when a simulated user starts"""
        # Simulate login if needed
        pass

class WebSocketUser(HttpUser):
    """Load test for WebSocket connections"""
    wait_time = between(5, 10)

    @task
    def connect_websocket(self):
        """Simulate WebSocket connection"""
        # TODO: Implement WebSocket load testing
        pass
