#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
"""
COCO-based dataset for cross-image training.

For each sample, picks a random annotation as reference, then finds another
image in COCO with the same category as target. Returns:
  - ref_image: source image tensor [3, H, W]
  - ref_mask: binary mask of the reference instance [1, H, W]
  - target_image: target image tensor [3, H, W]
  - target_masks: all instance masks of the same category in target [N, H, W]
  - target_boxes: CxCyWH normalized boxes for all target instances [N, 4]
"""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms import v2


class CrossImageCOCODataset(Dataset):
    """COCO dataset returning same-category cross-image pairs."""

    def __init__(
        self,
        coco_root: str,
        ann_file: str,
        resolution: int = 1008,
        split: str = "train",
        deterministic: bool = False,
    ):
        self.coco_root = Path(coco_root)
        self.resolution = resolution
        self.split = split
        self.deterministic = deterministic

        self.coco = COCO(ann_file)

        # Build category → [annotation_ids] index (only annotations with masks)
        self.cat_to_anns = defaultdict(list)
        # Build image → category → [annotation_ids] index
        self.img_cat_to_anns = defaultdict(lambda: defaultdict(list))

        for ann_id, ann in self.coco.anns.items():
            if ann.get("iscrowd", 0):
                continue
            if ann.get("area", 0) < 100:  # skip tiny annotations
                continue
            cat_id = ann["category_id"]
            img_id = ann["image_id"]
            self.cat_to_anns[cat_id].append(ann_id)
            self.img_cat_to_anns[img_id][cat_id].append(ann_id)

        # Build category → [image_ids] for fast target lookup
        self.cat_to_imgs = defaultdict(set)
        for cat_id, ann_ids in self.cat_to_anns.items():
            for ann_id in ann_ids:
                img_id = self.coco.anns[ann_id]["image_id"]
                self.cat_to_imgs[cat_id].add(img_id)
        self.cat_to_imgs = {k: list(v) for k, v in self.cat_to_imgs.items()}

        # Flat list of all valid annotations for indexing
        self.all_anns = []
        for ann_ids in self.cat_to_anns.values():
            self.all_anns.extend(ann_ids)

        self.transform = v2.Compose([
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(size=(resolution, resolution)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.all_anns)

    def _load_image(self, img_id: int) -> Image.Image:
        info = self.coco.imgs[img_id]
        path = self.coco_root / self.split / info["file_name"]
        return Image.open(str(path)).convert("RGB")

    def _ann_to_mask(self, ann, img_h, img_w) -> np.ndarray:
        """Convert COCO annotation to binary mask [H, W]."""
        return self.coco.annToMask(ann).astype(np.float32)

    def _resize_mask(self, mask: np.ndarray) -> torch.Tensor:
        """Resize mask to model resolution."""
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
        mask_resized = mask_pil.resize(
            (self.resolution, self.resolution), Image.Resampling.NEAREST
        )
        return torch.from_numpy(np.array(mask_resized) / 255.0).float()

    def __getitem__(self, idx):
        # Pick reference annotation
        ref_ann_id = self.all_anns[idx]
        ref_ann = self.coco.anns[ref_ann_id]
        ref_img_id = ref_ann["image_id"]
        cat_id = ref_ann["category_id"]
        ref_info = self.coco.imgs[ref_img_id]

        # Pick a different target image with the same category
        candidates = [
            img_id for img_id in self.cat_to_imgs[cat_id] if img_id != ref_img_id
        ]
        if not candidates:
            # Fallback: use same image (self-supervised)
            target_img_id = ref_img_id
        elif self.deterministic:
            target_img_id = candidates[idx % len(candidates)]
        else:
            target_img_id = random.choice(candidates)

        # Load reference image and mask
        ref_image = self._load_image(ref_img_id)
        ref_mask = self._ann_to_mask(ref_ann, ref_info["height"], ref_info["width"])

        # Load target image and all masks of the same category
        target_image = self._load_image(target_img_id)
        target_info = self.coco.imgs[target_img_id]
        target_ann_ids = self.img_cat_to_anns[target_img_id][cat_id]
        target_anns = [self.coco.anns[a] for a in target_ann_ids]

        # Build target masks and boxes
        target_masks = []
        target_boxes = []  # CxCyWH normalized
        th, tw = target_info["height"], target_info["width"]
        for ann in target_anns:
            mask = self._ann_to_mask(ann, th, tw)
            target_masks.append(self._resize_mask(mask))

            # COCO bbox is [x, y, w, h] in pixels
            x, y, w, h = ann["bbox"]
            cx = (x + w / 2) / tw
            cy = (y + h / 2) / th
            nw = w / tw
            nh = h / th
            target_boxes.append([cx, cy, nw, nh])

        # Transform images
        ref_tensor = v2.functional.to_image(ref_image).to(torch.uint8)
        ref_tensor = self.transform(ref_tensor)

        target_tensor = v2.functional.to_image(target_image).to(torch.uint8)
        target_tensor = self.transform(target_tensor)

        # Resize reference mask
        ref_mask_tensor = self._resize_mask(ref_mask)

        # Stack target masks
        if target_masks:
            target_masks_tensor = torch.stack(target_masks)  # [N, H, W]
            target_boxes_tensor = torch.tensor(target_boxes, dtype=torch.float32)  # [N, 4]
        else:
            target_masks_tensor = torch.zeros(0, self.resolution, self.resolution)
            target_boxes_tensor = torch.zeros(0, 4)

        return {
            "ref_image": ref_tensor,           # [3, H, W]
            "ref_mask": ref_mask_tensor,        # [H, W]
            "target_image": target_tensor,      # [3, H, W]
            "target_masks": target_masks_tensor, # [N, H, W]
            "target_boxes": target_boxes_tensor, # [N, 4] CxCyWH normalized
            "category_id": cat_id,
        }
