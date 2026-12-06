# Evidence for the SPARGE_ATTN ROCm path

Generated output, not ground truth. All files were produced on one AMD Instinct MI355X (gfx950) at
vllm-omni commit `bd68cb659a51f978e306409d8d081598fa9af324`.

- `sdpa_r1.mp4`, `sparge_100_r1.mp4`, `sparge_050_r1.mp4`, `sparge_025_r1.mp4`: Wan2.1-T2V-1.3B-Diffusers,
  prompt "A serene lakeside sunrise with mist over the water.", 480x832, 81 frames, 50 steps, seed 42,
  self-attention on `TORCH_SDPA` or on `SPARGE_ATTN` with top-k 1.0 / 0.5 / 0.25 (cross-attention on `TORCH_SDPA`).
- `grid.png`: frames 0 / 40 / 80 of those four videos, one row per video in the order above.
- `psnr.py`: per-frame PSNR of each video against `sdpa_r1.mp4`.
- `bench_sparge_attn.json`: output of `benchmarks/kernels/bench_sparge_attn.py --device cuda:0
  --topks 0.1,0.25,0.5,0.75,1.0 --warmup 5 --iters 20 --rounds 3` (host name removed).
