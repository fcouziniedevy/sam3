#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
"""
Evaluate cross-image transfer using only appearance features (no grid).

Supports multiple reference images. For each reference, encodes a mask →
appearance geo_feats, runs on the target, then merges all detections with
NMS to keep the best match per object.

Usage:
    # Single reference (auto-mask from center point):
    python scripts/eval_appearance.py --img1 ref.jpg --img2 target.jpg

    # Single reference with explicit mask:
    python scripts/eval_appearance.py --img1 ref.jpg --img2 target.jpg --mask ref_mask.png

    # Multiple references (auto-mask each):
    python scripts/eval_appearance.py --img1 ref1.jpg ref2.jpg ref3.jpg --img2 target.jpg

    # Multiple references with masks:
    python scripts/eval_appearance.py --img1 ref1.jpg ref2.jpg --img2 target.jpg --mask mask1.png mask2.png
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from importlib.resources import files
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_bbox, plot_mask_contour


def load_mask(mask_path: str) -> torch.Tensor:
    mask_img = Image.open(mask_path).convert("L")
    mask_np = np.array(mask_img)
    mask_binary = (mask_np > 128).astype(np.float32)
    return torch.from_numpy(mask_binary)


def auto_generate_mask(image, bpe_path, threshold, device):
    """Segment the central object using a full model with center point prompt."""
    auto_model = build_sam3_image_model(bpe_path=bpe_path)
    auto_processor = Sam3Processor(auto_model, confidence_threshold=threshold)
    w, h = image.size
    auto_state = auto_processor.set_image(image)
    auto_state = auto_processor.add_prompt(
        {"type": "point", "point": [w / 2, h / 2], "label": True}, auto_state
    )
    auto_state = auto_processor.add_prompt({"type": "text", "text": "cell"}, auto_state)
    auto_state = auto_processor._forward_grounding(auto_state)
    if "masks" not in auto_state or len(auto_state["masks"]) == 0:
        raise RuntimeError("No object detected at center point")

    # Pick the mask whose center is closest to the image center
    cx, cy = w / 2, h / 2
    best_idx, best_dist = 0, float("inf")
    for i, m in enumerate(auto_state["masks"]):
        ys, xs = torch.where(m.squeeze())
        if len(ys) == 0:
            continue
        dist = (xs.float().mean() - cx) ** 2 + (ys.float().mean() - cy) ** 2
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    mask = auto_state["masks"][best_idx].squeeze().cpu().float()
    del auto_model, auto_processor
    return mask


def extract_appearance(model, processor, image, mask):
    """Encode mask on image and return cloned geo_feats."""
    state = processor.set_image(image)
    state = processor.add_prompt({"type": "mask", "mask": mask, "label": True}, state)
    return state["geo_feats"].clone(), state["geo_masks"].clone()


def run_on_target(model, processor, image2, geo_feats, geo_masks, text, device):
    """Run appearance-only inference on target image, return boxes/scores."""
    state = processor.set_image(image2)
    with torch.inference_mode():
        text_outputs = model.backbone.forward_text([text], device=device)
        state["backbone_out"].update(text_outputs)

        find_input = processor.find_stage
        txt_feats = state["backbone_out"]["language_features"][:, find_input.text_ids]
        txt_masks = state["backbone_out"]["language_mask"][find_input.text_ids]

        prompt = torch.cat([txt_feats, geo_feats], dim=0)
        prompt_mask = torch.cat([txt_masks, geo_masks], dim=1)
        state["prompt"] = prompt
        state["prompt_mask"] = prompt_mask

    state = processor._forward_grounding(state)
    return state


def main():
    parser = argparse.ArgumentParser(description="SAM3 Cross-Image Appearance-Only Evaluation")
    parser.add_argument("--img1", type=str, nargs="+", required=True, help="Source image(s)")
    parser.add_argument("--img2", type=str, required=True, help="Target image")
    parser.add_argument("--mask", type=str, nargs="*", default=None, help="Mask(s) for source images (omit for auto center-point)")
    parser.add_argument("--text", type=str, default=None, help="Optional text prompt")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--nms-threshold", type=float, default=0.5, help="NMS IoU threshold for merging detections")
    parser.add_argument("--checkpoint", type=str, default=None, help="Fine-tuned geometry encoder checkpoint")
    parser.add_argument("--save_dir", type=str, default=None, help="Folder to save image")
    args = parser.parse_args()

    if args.mask and len(args.mask) != len(args.img1):
        parser.error(f"Number of masks ({len(args.mask)}) must match number of source images ({len(args.img1)})")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.autocast(device, dtype=torch.bfloat16):
        bpe_path = str(files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))

        # Pool-only geo_config for cross-image transfer
        geo_config = {
            'points_direct_project': False, 'points_pos_enc': False,
            'boxes_direct_project': False, 'boxes_pos_enc': False,
            'masks_direct_project': False, 'masks_pos_enc': False,
        }
        model = build_sam3_image_model(bpe_path=bpe_path, geo_config=geo_config)
        if args.checkpoint:
            state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
            model.geometry_encoder.load_state_dict(state_dict)
            print(f"Loaded fine-tuned geometry encoder from {args.checkpoint}")

        image2 = Image.open(args.img2).convert("RGB")
        text = args.text if args.text else "object"

        # Process each reference image
        ref_images = []
        ref_masks = []
        all_boxes = []
        all_scores = []

        for idx, img1_path in enumerate(args.img1):
            image1 = Image.open(img1_path).convert("RGB")
            ref_images.append(image1)

            # Get or generate mask
            if args.mask:
                mask = load_mask(args.mask[idx])
            else:
                print(f"Auto-generating mask for {os.path.basename(img1_path)}...")
                mask = auto_generate_mask(image1, bpe_path, args.threshold, device)
            ref_masks.append(mask)

            # Extract appearance
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            geo_feats, geo_masks = extract_appearance(model, processor, image1, mask)
            print(f"[{idx}] {os.path.basename(img1_path)}: geo_feats {geo_feats.shape}")

            # Run on target
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            state2 = run_on_target(model, processor, image2, geo_feats, geo_masks, text, device)

            n = len(state2.get("masks", []))
            print(f"[{idx}] {os.path.basename(img1_path)}: {n} detections on target")

            if n > 0:
                all_boxes.append(state2["boxes"])       # [n, 4] XYXY
                all_scores.append(state2["scores"])     # [n]

        # Merge detections from all references with NMS
        if all_boxes:
            merged_boxes = torch.cat(all_boxes, dim=0)
            merged_scores = torch.cat(all_scores, dim=0)

            if len(args.img1) > 1:
                keep = torchvision.ops.nms(merged_boxes, merged_scores, args.nms_threshold)
                merged_boxes = merged_boxes[keep]
                merged_scores = merged_scores[keep]
                print(f"After NMS: {len(keep)} detections (from {sum(len(b) for b in all_boxes)} total)")
            else:
                print(f"{len(merged_boxes)} detections")
        else:
            merged_boxes = torch.zeros(0, 4)
            merged_scores = torch.zeros(0)

        n_detected = len(merged_boxes)
        n_refs = len(ref_images)

        # Visualize: references on top row, target on bottom (or side-by-side if 1 ref)
        if n_refs == 1:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
            ax1.imshow(ref_images[0])
            plot_mask_contour(ref_masks[0], ax=ax1)
            ax1.set_title(f"Source: {os.path.basename(args.img1[0])}")
            ax1.axis("off")
            ax_target = ax2
        else:
            fig = plt.figure(figsize=(max(5 * n_refs, 10), 12))
            # Top row: references
            for i in range(n_refs):
                ax = fig.add_subplot(2, n_refs, i + 1)
                ax.imshow(ref_images[i])
                plot_mask_contour(ref_masks[i], ax=ax)
                ax.set_title(f"Ref {i}: {os.path.basename(args.img1[i])}", fontsize=9)
                ax.axis("off")
            # Bottom row: target spanning full width
            ax_target = fig.add_subplot(2, 1, 2)

        ax_target.imshow(image2)
        w2, h2 = image2.size
        cmap = plt.cm.RdYlGn
        for i in range(n_detected):
            prob = merged_scores[i].item()
            cmap_val = (prob - args.threshold) / (1 - args.threshold)
            color = cmap(cmap_val)[:3]
            plot_bbox(h2, w2, merged_boxes[i].cpu(),
                      text=f"{prob:.2f}", box_format="XYXY",
                      color=color, relative_coords=False, ax=ax_target)
        title = f"Target: {os.path.basename(args.img2)} ({n_detected} detected)"
        if args.checkpoint:
            title += " [fine-tuned]"
        ax_target.set_title(title)
        ax_target.axis("off")

        fig.suptitle("Cross-Image Appearance Transfer", fontsize=14)
        fig.tight_layout()
        if args.save_dir:
            import uuid
            os.makedirs(args.save_dir, exist_ok=True)
            plt.savefig(os.path.join(args.save_dir, f"{uuid.uuid4().hex[:8]}.png"), bbox_inches='tight', dpi=150)
            plt.close()
        else:
            plt.show()


if __name__ == "__main__":
    main()
