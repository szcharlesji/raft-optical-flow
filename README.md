# test-raft-optical-flow

RAFT (Recurrent All-Pairs Field Transforms) optical flow for videos using torchvision.

Input a video → output a video of colorful visualized optical flows.

## Quick Start

```bash
# Install deps (first time)
uv sync

# Run on a video (uses MPS on Apple Silicon, falls back to CPU)
uv run python main.py input.mp4 flow_out.mp4

# Faster (lower res inference)
uv run python main.py input.mp4 flow_out.mp4 --max-size 512

# Side-by-side (original | flow)
uv run python main.py input.mp4 flow_out.mp4 --side-by-side
```

## Options

- `--model small|large` — RAFT model (default: **large** for quality)
- `--device auto|mps|cpu` — force device (default: auto, prefers MPS on Mac)
- `--max-size 768` — max inference dimension (keeps aspect, rounds to multiple of 8)
- `--flow-threshold 0.75` — hide flow vectors smaller than this (pixels) — reduces noise in static areas
- `--side-by-side` — output original + flow visualization side-by-side

## How It Works

- Uses `raft_large` (default) or `raft_small` from torchvision
- Preprocesses frame pairs, runs RAFT, converts flow to RGB using `flow_to_image`
- Applies simple magnitude thresholding to suppress noise in near-static regions
- Resizes flow viz back to original video resolution for output
- Processes sequentially (memory friendly for long videos)

## Performance Notes (Mac / MPS)

- On Apple Silicon, runs on MPS by default (falls back to CPU if an op is unsupported).
- `raft_large` is ~20× more parameters than small → slower but much cleaner results.
- Use `--max-size 512` or `--flow-threshold 1.0` to trade quality for speed / less noise.
- Example: 12 s video @ 768 px with raft_large took a couple of minutes on M-series.
- For long videos or quick previews: `--model small --max-size 512 --flow-threshold 1.0`

## Output

- MP4 (mp4v), same FPS and resolution as input (or double width with `--side-by-side`)
- Pure colorful flow field by default (standard RAFT visualization)

## Requirements

- Python 3.14+
- uv (for dependency management)
- No system FFmpeg needed (uses opencv-python-headless)

## Example

```bash
# High quality (recommended)
uv run python main.py tape_measure_2_left_half.mp4 tape_flow.mp4 --max-size 768 --flow-threshold 0.75

# Faster preview
uv run python main.py tape_measure_2_left_half.mp4 tape_flow.mp4 --model small --max-size 512
```

Produces `tape_flow.mp4` (180 flow frames @ 15 fps).
