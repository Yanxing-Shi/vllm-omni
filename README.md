# Evidence for the SPARGE_ATTN ROCm path

Generated output, not ground truth. All files were produced on one AMD Instinct MI355X (gfx950) at
vllm-omni commit `a39dda8bc00cca4b7f24a0fe9293791192ed08f1`.

- `sdpa_r1.mp4`, `sparge_100_r1.mp4`, `sparge_050_r1.mp4`, `sparge_025_r1.mp4`: Wan2.1-T2V-1.3B-Diffusers,
  prompt "A serene lakeside sunrise with mist over the water.", 480x832, 81 frames, 50 steps, seed 42,
  self-attention on `TORCH_SDPA` or on `SPARGE_ATTN` with top-k 1.0 / 0.5 / 0.25 (cross-attention on `TORCH_SDPA`).
- `grid.png`: frames 0 / 40 / 80 of those four videos, one row per video in the order above.
- `psnr.py`: per-frame PSNR of each video against `sdpa_r1.mp4`.
- `bench_sparge_attn.json`: output of `benchmarks/kernels/bench_sparge_attn.py --device cuda:0
  --topks 0.1,0.25,0.5,0.75,1.0 --warmup 5 --iters 20 --rounds 3` (host name removed).
- `logs/`: raw logs of the ten end-to-end runs (default backend, `TORCH_SDPA`, `SPARGE_ATTN` top-k 1.0 / 0.5 / 0.25,
  two runs each; each log starts with the commit, the GPU index and the attention config, and reports generation
  time and peak reserved GPU memory), the benchmark output `bench.txt`, and the driver scripts. Home directory
  paths are rewritten to `/home/user`.
- `psnr.txt`: output of `psnr.py`.
- Kernel under test: `kernels-community/ck-sparge-attn` built from
  https://github.com/Yanxing-Shi/kernels-community/commit/4dc00634e263f39be85555b045f49fe9893b982e
  (Composable Kernel sources at ROCm/rocm-libraries commit d5d848b8e8ed681eee8e2747a26c2ec7131d1457), loaded through `LOCAL_KERNELS`.
