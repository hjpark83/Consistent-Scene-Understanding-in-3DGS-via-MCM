import torch
import numpy as np
from PIL import Image
import cv2


class DINOv2DepthEstimator:
    def __init__(self, method='depth_anything_v2', device='cuda'):
        self.device = device
        self.method = method
        self._init_depth_anything_v2()

    def _init_depth_anything_v2(self):
        """Initialize Depth Anything V2"""
        try:
            from transformers import pipeline

            # Use Depth Anything V2 Small for speed (can use Base or Large for accuracy)
            self.depth_pipeline = pipeline(
                task="depth-estimation",
                model="depth-anything/Depth-Anything-V2-Small-hf",
                device=0 if self.device == 'cuda' else -1
            )

        except Exception as e:
            print(f"Warning: Failed to load Depth Anything V2: {e}")

    @torch.no_grad()
    def estimate(self, image, dino_features=None):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        return self._estimate_depth_anything_v2(image)

    def _estimate_depth_anything_v2(self, image):
        result = self.depth_pipeline(image)
        depth_tensor = result['predicted_depth']
        depth = depth_tensor.squeeze().cpu().numpy()
        if depth.shape != (image.size[1], image.size[0]):
            depth = cv2.resize(depth, (image.size[0], image.size[1]), interpolation=cv2.INTER_LINEAR)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth

if __name__ == "__main__":
    estimator = DINOv2DepthEstimator(method='depth_anything_v2', device='cuda')