"""Tiền xử lý và tìm vùng liên thông bằng Pillow/NumPy, không OpenCV."""
from collections import deque
import numpy as np
from PIL import Image, ImageOps
import torch


def foreground(image):
    gray = np.asarray(image.convert('L'))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    # Giả thiết nền sáng hoặc tối tương đối đồng nhất ở viền ảnh.
    return gray < 140 if np.median(border) > 127 else gray > 115


def tensor_from_mask(mask, size, inner=None):
    ys, xs = np.where(mask)
    canvas = Image.new('L', (size, size), 0)
    if len(xs):
        crop = Image.fromarray((mask[ys.min():ys.max()+1, xs.min():xs.max()+1] * 255).astype('uint8'))
        crop.thumbnail((inner or size - 8, inner or size - 8), Image.Resampling.LANCZOS)
        canvas.paste(crop, ((size-crop.width)//2, (size-crop.height)//2))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


def digit_tensor(image):
    return tensor_from_mask(foreground(image), 28, 20)


def components(mask, min_area=30):
    """Liên thông 8 hướng; trả về bbox và mặt nạ riêng từng vật thể."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        queue = deque([(y, x)])
        visited[y, x] = True
        pixels = []
        while queue:
            cy, cx = queue.popleft()
            pixels.append((cy, cx))
            for dy, dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
                ny, nx = cy+dy, cx+dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny,nx] and not visited[ny,nx]:
                    visited[ny,nx] = True
                    queue.append((ny,nx))
        if len(pixels) < min_area:
            continue
        yy, xx = np.array(pixels).T
        left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)
        local = np.zeros((bottom-top, right-left), dtype=bool)
        local[yy-top, xx-left] = True
        yield (left, top, right, bottom), local
