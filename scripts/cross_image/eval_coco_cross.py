#!/usr/bin/env python3
"""
Generate cross-image transfer examples from COCO validation set.

Picks random same-category pairs, prompts with the reference mask,
runs detection on the target, and saves side-by-side figures.

Usage:
    python scripts/eval_coco_cross.py \
        --coco-root /path/to/coco \
        --ann-file /path/to/instances_val2017.json \
        --num-samples 20 --save-dir outputs/coco_cross
"""

import argparse
import os

import matplotlib.pyplot as plt
import torch
import torchvision
from importlib.resources import files
from PIL import Image

from dataset import CrossImageCOCODataset
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_bbox, plot_mask_contour


def extract_appearance(model, processor, image, mask):
    state = processor.set_image(image)
    state = processor.add_prompt({"type": "mask", "mask": mask, "label": True}, state)
    return state["geo_feats"].clone(), state["geo_masks"].clone()


def run_on_target(model, processor, image, geo_feats, geo_masks, text, device):
    state = processor.set_image(image)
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


def tensor_to_pil(tensor):
    """Convert normalized [3,H,W] tensor back to PIL Image."""
    img = tensor * 0.5 + 0.5  # undo normalize
    img = img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((img * 255).astype("uint8"))


def main():
    parser = argparse.ArgumentParser(description="COCO cross-image transfer examples")
    parser.add_argument("--coco-root", type=str, default="/data_ssd/coco2017/")
    parser.add_argument("--ann-file", type=str, default="/data_ssd/coco2017/annotations/instances_val2017.json")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--text", type=str, default="object")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default="outputs/coco_cross")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.save_dir, exist_ok=True)

    dataset = CrossImageCOCODataset(
        coco_root=args.coco_root, ann_file=args.ann_file,
        split=args.split, deterministic=True,
    )
    cat_names = {c["id"]: c["name"] for c in dataset.coco.cats.values()}


    indices = torch.randperm(len(dataset))[:args.num_samples]

    with torch.autocast(device, dtype=torch.bfloat16):
        bpe_path = str(files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))
        geo_config = {
            'points_direct_project': False, 'points_pos_enc': False,
            'boxes_direct_project': False, 'boxes_pos_enc': False,
            'masks_direct_project': False, 'masks_pos_enc': False,
        }
        model = build_sam3_image_model(bpe_path=bpe_path, geo_config=geo_config)
        if args.checkpoint:
            sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
            model.geometry_encoder.load_state_dict(sd)
            print(f"Loaded checkpoint: {args.checkpoint}")

        for i, idx in enumerate(indices):
            sample = dataset[idx]
            cat_name = cat_names.get(sample["category_id"], "?")
            ref_pil = tensor_to_pil(sample["ref_image"])
            tgt_pil = tensor_to_pil(sample["target_image"])
            ref_mask = sample["ref_mask"]
            gt_boxes = sample["target_boxes"]  # [N, 4] CxCyWH normalized

            # Extract appearance from reference
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            geo_feats, geo_masks = extract_appearance(model, processor, ref_pil, ref_mask)

            # Run on target
            processor = Sam3Processor(model, confidence_threshold=args.threshold)
            state = run_on_target(model, processor, tgt_pil, geo_feats, geo_masks, args.text, device)

            # NMS on predictions
            if len(state.get("masks", [])) > 0:
                keep = torchvision.ops.nms(state["boxes"], state["scores"], 0.5)
                state["boxes"] = state["boxes"][keep]
                state["scores"] = state["scores"][keep]
                state["masks"] = [state["masks"][k] for k in keep.cpu().tolist()]

            n_pred = len(state.get("masks", []))
            n_gt = len(gt_boxes)

            # Draw figure
            fig, (ax_ref, ax_tgt) = plt.subplots(1, 2, figsize=(20, 10))

            ax_ref.imshow(ref_pil)
            plot_mask_contour(ref_mask, ax=ax_ref, color=[1, 1, 0])
            ax_ref.set_title(f"Reference — {cat_name}")
            ax_ref.axis("off")

            ax_tgt.imshow(tgt_pil)
            w, h = tgt_pil.size

            # Convert GT to pixel XYXY for IoU matching
            gt_xyxy = []
            for j in range(n_gt):
                cx, cy, bw, bh = gt_boxes[j].tolist()
                gt_xyxy.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                (cx + bw / 2) * w, (cy + bh / 2) * h])

            def iou(b1, b2):
                ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = ((b1[2]-b1[0])*(b1[3]-b1[1]) +
                         (b2[2]-b2[0])*(b2[3]-b2[1]) - inter)
                return inter / union if union > 0 else 0

            # Classify each prediction as TP or FP
            matched_gt = set()
            pred_boxes_xyxy = []
            for j in range(n_pred):
                box = state["boxes"][j].cpu()
                pred_boxes_xyxy.append(box.tolist())
                prob = state["scores"][j].item()
                best_iou, best_gt = 0, -1
                for k, gb in enumerate(gt_xyxy):
                    if k in matched_gt:
                        continue
                    v = iou(box.tolist(), gb)
                    if v > best_iou:
                        best_iou, best_gt = v, k
                if best_iou > 0.5:
                    matched_gt.add(best_gt)
                    color = [0, 0.8, 0]  # green = TP
                    label = f"TP {prob:.2f}"
                else:
                    color = [1, 0.5, 0]  # orange = FP
                    label = f"FP {prob:.2f}"
                plot_bbox(h, w, box, box_format="XYXY",
                          text=label, color=color,
                          relative_coords=False, ax=ax_tgt)

            # Draw missed GT (FN)
            for k, gb in enumerate(gt_xyxy):
                if k not in matched_gt:
                    plot_bbox(h, w, gb, box_format="XYXY",
                              color=[1, 0, 0], linestyle="dashed",
                              text="MISSED", relative_coords=False, ax=ax_tgt)

            ax_tgt.set_title(f"Target — {n_pred} pred / {n_gt} GT ({cat_name})")
            ax_tgt.axis("off")

            fig.tight_layout()
            fig.savefig(os.path.join(args.save_dir, f"{i:03d}_{cat_name}.png"),
                        bbox_inches="tight", dpi=150)
            plt.close(fig)
            print(f"[{i+1}/{len(indices)}] {cat_name}: {n_pred} pred / {n_gt} GT")

    print(f"Saved {len(indices)} figures to {args.save_dir}")


if __name__ == "__main__":
    main()
