#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
"""
Fine-tune SAM3 geometry encoder for cross-image transfer.

Freezes the entire model except the geometry encoder, then trains on
cross-image pairs from COCO: given a reference mask on image1, predict
all same-category instances on image2.

Loss: dice + sigmoid focal (same as SAM3 training).
Mixed training: alternates cross-image and same-image steps.

Usage:
    python scripts/train_cross_image.py \
        --coco-root /path/to/coco \
        --ann-file /path/to/instances_train2017.json \
        --steps 5000 --lr 1e-4
"""

import argparse
import time

import torch
import torch.nn.functional as F
from importlib.resources import files
from torch.utils.data import DataLoader, Subset

from sam3 import build_sam3_image_model
from sam3.model.data_misc import FindStage, interpolate
from sam3.model.geometry_encoders import Prompt
from sam3.model.sam3_image_processor import Sam3Processor
from dataset import CrossImageCOCODataset


def dice_loss(inputs, targets):
    """Dice loss on flattened logits. inputs: [N, HW], targets: [N, HW]."""
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(1)
    denominator = inputs.sum(1) + targets.sum(1)
    return (1 - (numerator + 1) / (denominator + 1)).mean()


def focal_loss(inputs, targets, alpha=0.25, gamma=2):
    """Sigmoid focal loss on flattened logits. inputs: [N, HW], targets: [N, HW]."""
    p = inputs.sigmoid()
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean()


def match_predictions_to_targets(pred_masks, pred_scores, target_masks):
    """Simple greedy matching: for each target, pick the best unmatched prediction.

    Args:
        pred_masks: [Q, H, W] predicted mask logits (200 queries)
        pred_scores: [Q] confidence scores
        target_masks: [N, H, W] ground truth binary masks

    Returns:
        matched_pred: [N, H, W] matched prediction logits
        matched_target: [N, H, W] target masks
    """
    n_targets = target_masks.shape[0]
    if n_targets == 0:
        return None, None

    # Resize predictions to target resolution
    pred_up = interpolate(
        pred_masks[:, None].float(),
        size=target_masks.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[:, 0]  # [Q, H, W]

    # Compute IoU between all predictions and targets
    pred_binary = (pred_up.sigmoid() > 0.5).float()
    pred_flat = pred_binary.flatten(1)  # [Q, HW]
    tgt_flat = target_masks.flatten(1)  # [N, HW]

    # IoU matrix [Q, N]
    intersection = torch.mm(pred_flat, tgt_flat.t())
    pred_areas = pred_flat.sum(1, keepdim=True)
    tgt_areas = tgt_flat.sum(1, keepdim=True)
    union = pred_areas + tgt_areas.t() - intersection
    iou = intersection / (union + 1e-6)

    # Greedy matching
    matched_pred_idx = []
    used = set()
    for t in range(n_targets):
        scores = iou[:, t].clone()
        for u in used:
            scores[u] = -1
        best = scores.argmax().item()
        matched_pred_idx.append(best)
        used.add(best)

    matched_pred = pred_up[matched_pred_idx]  # [N, H, W]
    return matched_pred, target_masks


def train_step(model, processor, sample, device):
    """One cross-image training step.

    1. Encode ref_mask on ref_image → appearance geo_feats (pool-only)
    2. Encode fresh text on target_image
    3. Run decoder on target_image with ref appearance prompt
    4. Match predictions to GT, compute loss
    """
    ref_image = sample["ref_image"].to(device)      # [3, H, W]
    ref_mask = sample["ref_mask"].to(device)         # [H, W]
    target_image = sample["target_image"].to(device) # [3, H, W]
    target_masks = sample["target_masks"].to(device) # [N, H, W]
    target_boxes = sample["target_boxes"].to(device) # [N, 4]

    if target_masks.shape[0] == 0:
        return None

    # 1. Encode images through backbone (batch both for efficiency)
    img_batch = torch.stack([ref_image, target_image])  # [2, 3, H, W]
    backbone_out = {"img_batch_all_stages": img_batch}
    backbone_out.update(model.backbone.forward_image(img_batch))

    # Encode text
    text_outputs = model.backbone.forward_text(["object"], device=device)
    backbone_out.update(text_outputs)

    # 2. Encode ref_mask as geometric prompt on ref_image
    # Build FindStage pointing to ref image (index 0)
    ref_find = FindStage(
        img_ids=torch.tensor([0], device=device, dtype=torch.long),
        text_ids=torch.tensor([0], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    # Create mask prompt
    geometric_prompt = model._get_dummy_prompt()
    mask_tensor = ref_mask.view(1, 1, 1, *ref_mask.shape[-2:])
    labels = torch.ones(1, 1, device=device, dtype=torch.long)
    geometric_prompt.append_masks(mask_tensor, labels)

    # Encode prompt on ref_image features
    encoded = model._encode_prompt(
        backbone_out=backbone_out,
        find_input=ref_find,
        geometric_prompt=geometric_prompt,
    )
    ref_geo_feats = encoded["geo_feats"]   # [seq, 1, 256]
    ref_geo_masks = encoded["geo_masks"]   # [1, seq]

    # 3. Build prompt for target image: fresh text + ref appearance
    # Get text features indexed for target image
    tgt_find = FindStage(
        img_ids=torch.tensor([1], device=device, dtype=torch.long),
        text_ids=torch.tensor([0], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    txt_feats = backbone_out["language_features"][:, torch.tensor([0], device=device)]
    txt_masks = backbone_out["language_mask"][torch.tensor([0], device=device)]

    prompt = torch.cat([txt_feats, ref_geo_feats], dim=0)
    prompt_mask = torch.cat([txt_masks, ref_geo_masks], dim=1)

    # 4. Run encoder + decoder on target image
    out = model.forward_grounding(
        backbone_out=backbone_out,
        find_input=tgt_find,
        prompt=prompt,
        prompt_mask=prompt_mask,
    )

    # 5. Match predictions to GT and compute loss
    pred_masks = out["pred_masks"][0]  # [Q, h, w] - remove batch dim
    pred_logits = out["pred_logits"][0]  # [Q, 1]
    pred_scores = pred_logits.sigmoid().squeeze(-1)

    matched_pred, matched_target = match_predictions_to_targets(
        pred_masks, pred_scores, target_masks
    )
    if matched_pred is None:
        return None

    # Flatten for loss
    pred_flat = matched_pred.flatten(1)   # [N, HW]
    tgt_flat = matched_target.flatten(1)  # [N, HW]

    loss_dice = dice_loss(pred_flat, tgt_flat)
    loss_focal = focal_loss(pred_flat, tgt_flat)
    loss = loss_dice + 20 * loss_focal  # SAM3 uses 20x weight on focal

    return loss


def same_image_step(model, processor, sample, device):
    """Same-image training step to preserve single-image quality.

    Uses the ref_image with its own mask as both source and target.
    """
    ref_image = sample["ref_image"].to(device)
    ref_mask = sample["ref_mask"].to(device)

    # Encode single image
    img_batch = ref_image.unsqueeze(0)  # [1, 3, H, W]
    backbone_out = {"img_batch_all_stages": img_batch}
    backbone_out.update(model.backbone.forward_image(img_batch))

    text_outputs = model.backbone.forward_text(["object"], device=device)
    backbone_out.update(text_outputs)

    find = FindStage(
        img_ids=torch.tensor([0], device=device, dtype=torch.long),
        text_ids=torch.tensor([0], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    # Create mask prompt and encode
    geometric_prompt = model._get_dummy_prompt()
    mask_tensor = ref_mask.view(1, 1, 1, *ref_mask.shape[-2:])
    labels = torch.ones(1, 1, device=device, dtype=torch.long)
    geometric_prompt.append_masks(mask_tensor, labels)

    encoded = model._encode_prompt(
        backbone_out=backbone_out,
        find_input=find,
        geometric_prompt=geometric_prompt,
    )

    # Run forward with encoded prompt on the same image
    out = model.forward_grounding(
        backbone_out=backbone_out,
        find_input=find,
        prompt=encoded["prompt"],
        prompt_mask=encoded["prompt_mask"],
    )

    pred_masks = out["pred_masks"][0]  # [Q, h, w]
    pred_logits = out["pred_logits"][0]
    pred_scores = pred_logits.sigmoid().squeeze(-1)

    # Target is the ref_mask itself
    target = ref_mask.unsqueeze(0)  # [1, H, W]
    matched_pred, matched_target = match_predictions_to_targets(
        pred_masks, pred_scores, target
    )
    if matched_pred is None:
        return None

    pred_flat = matched_pred.flatten(1)
    tgt_flat = matched_target.flatten(1)

    loss_dice = dice_loss(pred_flat, tgt_flat)
    loss_focal = focal_loss(pred_flat, tgt_flat)
    return loss_dice + 20 * loss_focal


@torch.no_grad()
def validate(model, val_loader, device):
    """Run validation on cross-image pairs, return mean IoU and detection rate."""
    model.eval()
    ious = []
    detected = 0
    total_targets = 0

    for batch in val_loader:

        sample = {k: v[0] if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        ref_image = sample["ref_image"].to(device)
        ref_mask = sample["ref_mask"].to(device)
        target_image = sample["target_image"].to(device)
        target_masks = sample["target_masks"].to(device)

        if target_masks.shape[0] == 0:
            continue

        with torch.autocast(device, dtype=torch.bfloat16):
            # Encode both images
            img_batch = torch.stack([ref_image, target_image])
            backbone_out = {"img_batch_all_stages": img_batch}
            backbone_out.update(model.backbone.forward_image(img_batch))
            text_outputs = model.backbone.forward_text(["object"], device=device)
            backbone_out.update(text_outputs)

            # Encode ref mask
            ref_find = FindStage(
                img_ids=torch.tensor([0], device=device, dtype=torch.long),
                text_ids=torch.tensor([0], device=device, dtype=torch.long),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geometric_prompt = model._get_dummy_prompt()
            mask_tensor = ref_mask.view(1, 1, 1, *ref_mask.shape[-2:])
            labels = torch.ones(1, 1, device=device, dtype=torch.long)
            geometric_prompt.append_masks(mask_tensor, labels)

            encoded = model._encode_prompt(
                backbone_out=backbone_out, find_input=ref_find,
                geometric_prompt=geometric_prompt,
            )

            # Run on target
            tgt_find = FindStage(
                img_ids=torch.tensor([1], device=device, dtype=torch.long),
                text_ids=torch.tensor([0], device=device, dtype=torch.long),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            txt_feats = backbone_out["language_features"][:, torch.tensor([0], device=device)]
            txt_masks = backbone_out["language_mask"][torch.tensor([0], device=device)]
            prompt = torch.cat([txt_feats, encoded["geo_feats"]], dim=0)
            prompt_mask = torch.cat([txt_masks, encoded["geo_masks"]], dim=1)

            out = model.forward_grounding(
                backbone_out=backbone_out, find_input=tgt_find,
                prompt=prompt, prompt_mask=prompt_mask,
            )

        pred_masks = out["pred_masks"][0]  # [Q, h, w]
        pred_logits = out["pred_logits"][0]
        pred_scores = pred_logits.sigmoid().squeeze(-1)

        matched_pred, matched_target = match_predictions_to_targets(
            pred_masks, pred_scores, target_masks
        )
        if matched_pred is None:
            continue

        # Compute per-instance IoU
        pred_binary = (matched_pred.sigmoid() > 0.5).float()
        for j in range(matched_target.shape[0]):
            total_targets += 1
            p = pred_binary[j].flatten()
            t = matched_target[j].flatten()
            inter = (p * t).sum()
            union = p.sum() + t.sum() - inter
            iou = (inter / (union + 1e-6)).item()
            ious.append(iou)
            if iou > 0.5:
                detected += 1

    model.train()

    if not ious:
        return 0.0, 0.0

    mean_iou = sum(ious) / len(ious)
    detection_rate = detected / total_targets if total_targets > 0 else 0.0
    return mean_iou, detection_rate


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SAM3 geometry encoder for cross-image transfer")
    parser.add_argument("--coco-root", type=str, required=True, help="Path to COCO dataset root (contains train2017/)")
    parser.add_argument("--ann-file", type=str, required=True, help="Path to COCO annotations JSON")
    parser.add_argument("--steps", type=int, default=5000, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save-every", type=int, default=500, help="Save checkpoint every N steps")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--log-every", type=int, default=10, help="Log every N steps")
    parser.add_argument("--val-every", type=int, default=500, help="Validate every N steps")
    parser.add_argument("--val-samples", type=int, default=50, help="Number of validation samples")
    parser.add_argument("--val-ann-file", type=str, default=None, help="Val annotations JSON (defaults to --ann-file)")
    parser.add_argument("--val-split", type=str, default="val", help="Val image subdirectory")
    args = parser.parse_args()

    import os
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Build model with pool-only geo_config
    bpe_path = str(files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz"))
    geo_config = {
        'points_direct_project': False, 'points_pos_enc': False,
        'boxes_direct_project': False, 'boxes_pos_enc': False,
        'masks_direct_project': False, 'masks_pos_enc': False,
    }
    model = build_sam3_image_model(bpe_path=bpe_path, geo_config=geo_config)
    processor = Sam3Processor(model)

    # Freeze everything except geometry encoder
    trainable_params = []
    for name, param in model.named_parameters():
        if name.startswith("geometry_encoder"):
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Total params: {n_total:,}, Trainable (geometry_encoder): {n_trainable:,} ({100*n_trainable/n_total:.1f}%)")

    # Dataset and dataloader
    dataset = CrossImageCOCODataset(
        coco_root=args.coco_root,
        ann_file=args.ann_file,
        resolution=1008,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4, pin_memory=True)
    loader_iter = iter(loader)

    # Validation dataset — fixed subset for reproducible metrics
    val_ann_file = args.val_ann_file or args.ann_file
    val_dataset = CrossImageCOCODataset(
        coco_root=args.coco_root,
        ann_file=val_ann_file,
        resolution=1008,
        split=args.val_split,
        deterministic=True,
    )
    rng = torch.Generator().manual_seed(42)
    val_indices = torch.randperm(len(val_dataset), generator=rng)[:args.val_samples].tolist()
    val_subset = Subset(val_dataset, val_indices)
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, num_workers=2)

    # Optimizer
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    # Training loop
    model.train()
    running_loss = 0.0
    step = 0
    t0 = time.time()

    print(f"Starting training for {args.steps} steps...")

    # Baseline validation before any training
    mean_iou, det_rate = validate(model, val_loader, device)
    print(f"[Val] Step 0 (baseline) | mIoU: {mean_iou:.3f} | Det@0.5: {det_rate:.1%} ({len(val_subset)} samples)")

    while step < args.steps:
        # Get next batch (restart loader if exhausted)
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        # Unbatch (batch_size=1)
        sample = {k: v[0] if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        with torch.autocast(device, dtype=torch.bfloat16):
            # Alternate: cross-image on even steps, same-image on odd steps
            if step % 2 == 0:
                loss = train_step(model, processor, sample, device)
            else:
                loss = same_image_step(model, processor, sample, device)

        if loss is None:
            continue  # Skip samples with no targets

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        running_loss += loss.item()
        step += 1

        if step % args.log_every == 0:
            avg_loss = running_loss / args.log_every
            elapsed = time.time() - t0
            steps_per_sec = step / elapsed
            print(f"Step {step}/{args.steps} | Loss: {avg_loss:.4f} | {steps_per_sec:.1f} steps/s")
            running_loss = 0.0

        if step % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"geo_encoder_step{step}.pt")
            torch.save(model.geometry_encoder.state_dict(), ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

        if step % args.val_every == 0:
            mean_iou, det_rate = validate(model, val_loader, device)
            print(f"[Val] Step {step} | mIoU: {mean_iou:.3f} | Det@0.5: {det_rate:.1%} ({len(val_subset)} samples)")

    # Final save
    final_path = os.path.join(args.output_dir, "geo_encoder_final.pt")
    torch.save(model.geometry_encoder.state_dict(), final_path)
    print(f"Training complete. Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
