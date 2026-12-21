"""Fixed grayscale shape/texture and optional color blocks for local retrieval."""

import numpy as np
from PIL import Image

from .encode import unit


class Aesthetic:
    def __init__(self, color=True):
        self.color = color

    def images(self, images):
        vectors = []
        for im in images:
            rgb = np.asarray(
                im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
            )
            gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            gy, gx = np.gradient(gray)
            angle = (np.arctan2(gy, gx) % np.pi) * (8 / np.pi)
            bins = np.minimum(angle.astype(int), 7)
            mag = np.hypot(gx, gy)
            y, x = np.indices(gray.shape)
            hist = np.bincount(
                ((y // 32 * 4 + x // 32) * 8 + bins).ravel(),
                weights=mag.ravel(),
                minlength=128,
            )
            lbp = np.zeros((126, 126), np.uint8)
            for bit, (dy, dx) in enumerate(
                [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
            ):
                neighbor = gray[1 + dy : 127 + dy, 1 + dx : 127 + dx]
                lbp |= (neighbor >= gray[1:-1, 1:-1]).astype(np.uint8) << bit
            texture = np.bincount(lbp.ravel(), minlength=256)
            blocks = [unit(np.sqrt(hist)), unit(np.sqrt(texture))]
            if self.color:
                rgb = rgb.astype(int) // 32
                color = np.bincount(
                    (rgb[:, :, 0] * 64 + rgb[:, :, 1] * 8 + rgb[:, :, 2]).ravel(),
                    minlength=512,
                )
                blocks.append(0.5 * unit(np.sqrt(color)))
            vectors.append(unit(np.concatenate(blocks)))
        return np.stack(vectors)
