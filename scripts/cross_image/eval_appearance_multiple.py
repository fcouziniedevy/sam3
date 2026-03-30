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


def _run_auto_detection(image, auto_model, threshold):
    """Run detection on center point and return the state + best index."""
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

    # Pick the detection whose center is closest to the image center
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
    return auto_state, best_idx


def auto_generate_mask(image, auto_model, threshold):
    """Segment the central object using a full model with center point prompt."""
    auto_state, best_idx = _run_auto_detection(image, auto_model, threshold)
    return auto_state["masks"][best_idx].squeeze().cpu().float()


def auto_generate_box(image, auto_model, threshold, min_size=80):
    """Detect the central object and return its box as [x, y, w, h] pixels."""
    auto_state, best_idx = _run_auto_detection(image, auto_model, threshold)
    # boxes are XYXY format
    box_xyxy = auto_state["boxes"][best_idx].cpu().float()
    x1, y1, x2, y2 = box_xyxy.tolist()
    img_w, img_h = image.size
    return pad_box_to_min_size([x1, y1, x2 - x1, y2 - y1], img_w, img_h, min_size)


def pad_box_to_min_size(box_xywh, img_w, img_h, min_size=80):
    """Expand a [x, y, w, h] box so both sides are at least min_size pixels."""
    x, y, w, h = box_xywh
    cx, cy = x + w / 2, y + h / 2
    w = max(w, min_size)
    h = max(h, min_size)
    x = max(0, min(cx - w / 2, img_w - w))
    y = max(0, min(cy - h / 2, img_h - h))
    return [x, y, w, h]


def mask_to_box_xywh(mask):
    """Convert a binary mask tensor to [x, y, w, h] in pixels."""
    ys, xs = torch.where(mask.squeeze() > 0.5)
    x1, y1 = xs.min().item(), ys.min().item()
    x2, y2 = xs.max().item(), ys.max().item()
    return [x1, y1, x2 - x1, y2 - y1]


def draw_prompt(ax, vizdata, color=[1, 1, 0], img_size=None):
    """Draw a prompt visualization (mask contour or box) on an axes."""
    kind, data = vizdata
    if kind == "mask":
        plot_mask_contour(data, ax=ax, color=color)
    elif kind == "box":
        x, y, w, h = data
        img_w, img_h = img_size
        plot_bbox(img_h, img_w, [x, y, w, h], box_format="XYWH",
                  color=color, linestyle="dashed", text="PROMPT",
                  relative_coords=False, ax=ax)



def extract_appearance(model, processor, image, prompt):
    """Encode a prompt on image and return cloned geo_feats.

    Args:
        prompt: dict with 'type' key ('mask' or 'box') and corresponding data.
    """
    state = processor.set_image(image)
    state = processor.add_prompt(prompt, state)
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
    parser.add_argument("--ref_imgs_dir", type=str, nargs="+", required=True, help="Folder containing ref images")
    parser.add_argument("--target", type=str, required=True, help="Target image")
    parser.add_argument("--text", type=str, default=None, help="Optional text prompt")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--nms-threshold", type=float, default=0.5, help="NMS IoU threshold for merging detections")
    parser.add_argument("--checkpoint", type=str, default=None, help="Fine-tuned geometry encoder checkpoint")
    parser.add_argument("--save_dir", type=str, default=None, help="Folder to save image")
    parser.add_argument("--prompt-type", type=str, default="auto-mask",
                        choices=["auto-mask", "auto-box"],
                        help="Prompt type: 'auto-mask' (detect center object mask) or 'auto-box' (detect center object box)")
    parser.add_argument("--min-prompt-size", type=int, default=80,
                        help="Minimum prompt box size in pixels; small prompts are padded (default: 80)")
    args = parser.parse_args()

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

        image2 = Image.open(args.target).convert("RGB")
        text = args.text if args.text else "object"

        # Collect all reference image paths from directories
        img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        ref_paths = []
        for d in args.ref_imgs_dir:
            if os.path.isfile(d):
                ref_paths.append(d)
            elif os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if os.path.splitext(f)[1].lower() in img_extensions:
                        ref_paths.append(os.path.join(d, f))
            else:
                print(f"Warning: {d} is not a file or directory, skipping")
        if not ref_paths:
            raise RuntimeError("No reference images found")
        print(f"Found {len(ref_paths)} reference images")

        # Step 1: generate prompts for each reference
        ref_images = []
        ref_prompts = []  # list of prompt dicts
        ref_vizdata = []  # data for visualizing the prompt on the reference

        min_size = args.min_prompt_size
        if args.prompt_type == "auto-mask":
            print("Generating reference masks...")
            auto_model = build_sam3_image_model(bpe_path=bpe_path)
            for img1_path in ref_paths:
                image1 = Image.open(img1_path).convert("RGB")
                ref_images.append(image1)
                print(f"  Auto-generating mask for {os.path.basename(img1_path)}...")
                mask = auto_generate_mask(image1, auto_model, args.threshold)
                box_xywh = mask_to_box_xywh(mask)
                _, _, bw, bh = box_xywh
                if bw < min_size or bh < min_size:
                    img_w, img_h = image1.size
                    box = pad_box_to_min_size(box_xywh, img_w, img_h, min_size)
                    print(f"    Mask too small ({bw:.0f}x{bh:.0f}), using padded box prompt")
                    ref_prompts.append({"type": "box", "box": box, "label": True})
                    ref_vizdata.append(("box", box))
                else:
                    ref_prompts.append({"type": "mask", "mask": mask, "label": True})
                    ref_vizdata.append(("mask", mask))
            del auto_model
            torch.cuda.empty_cache()
        else:  # auto-box
            print("Generating reference boxes...")
            auto_model = build_sam3_image_model(bpe_path=bpe_path)
            for img1_path in ref_paths:
                image1 = Image.open(img1_path).convert("RGB")
                ref_images.append(image1)
                print(f"  Auto-generating box for {os.path.basename(img1_path)}...")
                box = auto_generate_box(image1, auto_model, args.threshold, min_size)
                ref_prompts.append({"type": "box", "box": box, "label": True})
                ref_vizdata.append(("box", box))
            del auto_model
            torch.cuda.empty_cache()

        # Step 2: extract appearance and run on target with pool-only model
        all_boxes = []
        all_scores = []
        all_ref_ids = []  # track which reference each detection came from
        per_ref_states = []  # per-reference detection results

        for idx, img1_path in enumerate(ref_paths):
            image1 = ref_images[idx]

            # Extract appearance
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            geo_feats, geo_masks = extract_appearance(model, processor, image1, ref_prompts[idx])
            print(f"[{idx}] {os.path.basename(img1_path)}: geo_feats {geo_feats.shape}")

            # Run on target
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            state2 = run_on_target(model, processor, image2, geo_feats, geo_masks, text, device)

            n = len(state2.get("masks", []))
            print(f"[{idx}] {os.path.basename(img1_path)}: {n} detections on target")

            per_ref_states.append(state2)

            if n > 0:
                all_boxes.append(state2["boxes"])       # [n, 4] XYXY
                all_scores.append(state2["scores"])     # [n]
                all_ref_ids.extend([idx] * n)

        # Merge detections from all references with NMS
        if all_boxes:
            merged_boxes = torch.cat(all_boxes, dim=0)
            merged_scores = torch.cat(all_scores, dim=0)
            merged_ref_ids = torch.tensor(all_ref_ids, dtype=torch.long)

            if len(ref_paths) > 1:
                keep = torchvision.ops.nms(merged_boxes, merged_scores, args.nms_threshold)
                keep_cpu = keep.cpu()
                merged_boxes = merged_boxes[keep]
                merged_scores = merged_scores[keep]
                merged_ref_ids = merged_ref_ids[keep_cpu]
                print(f"After NMS: {len(keep)} detections (from {sum(len(b) for b in all_boxes)} total)")
            else:
                print(f"{len(merged_boxes)} detections")
        else:
            merged_boxes = torch.zeros(0, 4)
            merged_scores = torch.zeros(0)
            merged_ref_ids = torch.zeros(0, dtype=torch.long)

        n_detected = len(merged_boxes)
        n_refs = len(ref_images)

        # Save per-reference figures
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            for idx in range(n_refs):
                state2 = per_ref_states[idx]
                n = len(state2.get("masks", []))
                fig_ref, (ax_src, ax_tgt) = plt.subplots(1, 2, figsize=(20, 10))

                ax_src.imshow(ref_images[idx])
                draw_prompt(ax_src, ref_vizdata[idx], img_size=ref_images[idx].size)
                ax_src.set_title(f"Source: {os.path.basename(ref_paths[idx])}")
                ax_src.axis("off")

                ax_tgt.imshow(image2)
                w2, h2 = image2.size
                cmap = plt.cm.RdYlGn
                for i in range(n):
                    prob = state2["scores"][i].item()
                    cmap_val = (prob - args.threshold) / (1 - args.threshold)
                    color = cmap(cmap_val)[:3]
                    plot_bbox(h2, w2, state2["boxes"][i].cpu(),
                              text=f"{prob:.2f}", box_format="XYXY",
                              color=color, relative_coords=False, ax=ax_tgt)
                ax_tgt.set_title(f"Target ({n} detected)")
                ax_tgt.axis("off")

                fig_ref.tight_layout()
                ref_name = os.path.splitext(os.path.basename(ref_paths[idx]))[0]
                fig_ref.savefig(os.path.join(args.save_dir, f"ref_{idx}_{ref_name}.png"),
                                bbox_inches='tight', dpi=150)
                plt.close(fig_ref)
                print(f"Saved per-reference figure for ref {idx}")

        # Assign a distinct color per reference
        ref_cmap = plt.colormaps["tab10" if n_refs <= 10 else "tab20"]
        ref_colors = [ref_cmap(i / max(n_refs - 1, 1))[:3] for i in range(n_refs)]

        # Visualize: references on top row, target on bottom (or side-by-side if 1 ref)
        if n_refs == 1:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
            ax1.imshow(ref_images[0])
            draw_prompt(ax1, ref_vizdata[0], color=ref_colors[0], img_size=ref_images[0].size)
            ax1.set_title(f"Ref 0: {os.path.basename(ref_paths[0])}", color=ref_colors[0], fontweight="bold")
            ax1.axis("off")
            # Colored border
            for spine in ax1.spines.values():
                spine.set_edgecolor(ref_colors[0])
                spine.set_linewidth(4)
                spine.set_visible(True)
            ax_target = ax2
        else:
            fig = plt.figure(figsize=(max(5 * n_refs, 10), 20))
            gs = fig.add_gridspec(2, n_refs, height_ratios=[1, 3], hspace=0.15)
            # Top row: references with colored borders
            for i in range(n_refs):
                ax = fig.add_subplot(gs[0, i])
                ax.imshow(ref_images[i])
                draw_prompt(ax, ref_vizdata[i], color=ref_colors[i], img_size=ref_images[i].size)
                n_matches = (merged_ref_ids == i).sum().item() if n_detected > 0 else 0
                ax.set_title(f"Ref {i} ({n_matches} match{'es' if n_matches != 1 else ''})",
                             color=ref_colors[i], fontweight="bold", fontsize=9)
                ax.axis("off")
                for spine in ax.spines.values():
                    spine.set_edgecolor(ref_colors[i])
                    spine.set_linewidth(4)
                    spine.set_visible(True)
            # Bottom row: target spanning full width
            ax_target = fig.add_subplot(gs[1, :])

        ax_target.imshow(image2)
        w2, h2 = image2.size
        for i in range(n_detected):
            prob = merged_scores[i].item()
            ref_idx = merged_ref_ids[i].item()
            color = ref_colors[ref_idx]
            plot_bbox(h2, w2, merged_boxes[i].cpu(),
                      text=f"R{ref_idx} {prob:.2f}", box_format="XYXY",
                      color=color, relative_coords=False, ax=ax_target)
        title = f"Target: {os.path.basename(args.target)} ({n_detected} detected)"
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
