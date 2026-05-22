import argparse
from pathlib import Path

import cv2
import torch
import torchvision.transforms.functional as F
from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
from torchvision.utils import flow_to_image
from tqdm import tqdm


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def make_divisible(n: int, d: int = 8) -> int:
    return max(d, (n // d) * d)


def get_inference_size(h: int, w: int, max_size: int = 768) -> tuple[int, int]:
    """Return (new_h, new_w) divisible by 8, preserving aspect, max side ~max_size."""
    if max(h, w) <= max_size:
        new_h, new_w = h, w
    else:
        scale = max_size / max(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
    # ensure divisible by 8
    new_h = make_divisible(new_h, 8)
    new_w = make_divisible(new_w, 8)
    # keep even for safety with some codecs
    new_h = new_h if new_h % 2 == 0 else new_h + 1
    new_w = new_w if new_w % 2 == 0 else new_w + 1
    return new_h, new_w


def preprocess(img1: torch.Tensor, img2: torch.Tensor, size: tuple[int, int], transform) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize to inference size and apply RAFT transforms (→[-1,1])."""
    img1 = F.resize(img1, size=size, antialias=False)
    img2 = F.resize(img2, size=size, antialias=False)
    return transform(img1, img2)


def flow_to_color(flow: torch.Tensor) -> torch.Tensor:
    """Convert (2,H,W) or (N,2,H,W) flow to uint8 RGB visualization."""
    return flow_to_image(flow)


def main():
    parser = argparse.ArgumentParser(description="Compute RAFT optical flow for a video and output a visualized flow video.")
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("output", type=Path, help="Output flow visualization video (.mp4)")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto", help="Compute device (default: auto)")
    parser.add_argument("--model", choices=["small", "large"], default="large", help="RAFT model size (default: large for better quality)")
    parser.add_argument("--max-size", type=int, default=768, help="Max inference dimension (default 768)")
    parser.add_argument("--flow-threshold", type=float, default=0.75, help="Suppress flow below this magnitude (pixels) to reduce noise")
    parser.add_argument("--side-by-side", action="store_true", help="Output side-by-side original + flow")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")

    device = get_device(args.device)
    print(f"Using device: {device}")

    # Select model
    if args.model == "large":
        Model = raft_large
        Weights = Raft_Large_Weights
        model_name = "raft_large"
    else:
        Model = raft_small
        Weights = Raft_Small_Weights
        model_name = "raft_small"

    weights = Weights.DEFAULT
    model = Model(weights=weights, progress=True).to(device).eval()
    print(f"Loaded {model_name} ({sum(p.numel() for p in model.parameters()):,} params)")

    # Open input
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Input: {in_w}x{in_h} @ {fps:.2f} fps, {total_frames} frames")

    # Inference size (div by 8)
    inf_h, inf_w = get_inference_size(in_h, in_w, args.max_size)
    print(f"Inference size: {inf_w}x{inf_h} (÷8)")

    # Output writer (same fps, same or double width)
    out_w = in_w * 2 if args.side_by_side else in_w
    out_h = in_h
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open output writer: {args.output}")

    # Read first frame
    ret, prev_bgr = cap.read()
    if not ret:
        cap.release()
        writer.release()
        raise RuntimeError("Video has no frames")

    prev_rgb = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB)
    prev_t = torch.from_numpy(prev_rgb).permute(2, 0, 1).float() / 255.0  # [3,H,W] in [0,1]

    pbar = tqdm(total=total_frames - 1, desc="Computing flow", unit="pair")

    frame_idx = 1
    try:
        while True:
            ret, curr_bgr = cap.read()
            if not ret:
                break

            curr_rgb = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2RGB)
            curr_t = torch.from_numpy(curr_rgb).permute(2, 0, 1).float() / 255.0

            # Preprocess pair
            transform = weights.transforms()
            img1, img2 = preprocess(prev_t.unsqueeze(0), curr_t.unsqueeze(0), (inf_h, inf_w), transform)
            img1 = img1.to(device)
            img2 = img2.to(device)

            # Inference (RAFT returns list of refinements)
            with torch.no_grad():
                try:
                    flows = model(img1, img2)
                except Exception as e:
                    if device.type == "mps":
                        print(f"\nMPS error ({e}), falling back to CPU for this pair...")
                        model = model.to("cpu")
                        img1, img2 = img1.cpu(), img2.cpu()
                        flows = model(img1, img2)
                        model = model.to(device)
                    else:
                        raise

            flow = flows[-1][0]  # final refinement, (2, H, W)

            # Simple noise reduction: zero out very small flows
            if args.flow_threshold > 0:
                mag = torch.sqrt(flow[0] ** 2 + flow[1] ** 2)
                mask = (mag > args.flow_threshold).to(flow.dtype)
                flow = flow * mask.unsqueeze(0)

            # Visualize
            flow_viz = flow_to_color(flow.cpu())  # (3, inf_h, inf_w) uint8

            # Resize viz back to input resolution
            flow_viz = F.resize(flow_viz, size=(in_h, in_w), antialias=True)  # keep quality

            if args.side_by_side:
                orig = torch.from_numpy(prev_rgb).permute(2, 0, 1)  # [3,H,W] uint8
                combined = torch.cat([orig, flow_viz], dim=2)  # [3, H, 2W]
                out_bgr = cv2.cvtColor(combined.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
            else:
                out_bgr = cv2.cvtColor(flow_viz.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)

            writer.write(out_bgr)

            # Advance
            prev_t = curr_t
            prev_bgr = curr_bgr
            pbar.update(1)
            frame_idx += 1

    finally:
        pbar.close()
        cap.release()
        writer.release()

    print(f"\nDone. Wrote {args.output} ({frame_idx - 1} flow frames) using {model_name}")


if __name__ == "__main__":
    main()
