# Evidence for the SPARGE_ATTN ROCm path

Generated output, not ground truth. All files were produced on one AMD Instinct MI355X (gfx950) of a shared
8-GPU machine at vllm-omni commit `25a111b3d740319a5e833bd54e3742abcbe353c5`.

- `*_r1.mp4`, `*_r2.mp4`: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (revision `0fad780a534b6463e45facd96134c9f345acfa5b`), prompt "A serene lakeside sunrise with mist over the water.",
  480x832, 81 frames at 24 fps (3.375 s), 50 steps, seed 42, two runs per attention config: `default` (no attention config), `sdpa`
  (`TORCH_SDPA`), `sparge_100` / `sparge_050` / `sparge_025` (self-attention on `SPARGE_ATTN` with top-k
  1.0 / 0.5 / 0.25, cross-attention on `TORCH_SDPA`). `md5.txt` lists their checksums.
- `grid.png`: frames 0 / 40 / 80 of `sdpa_r1`, `sparge_100_r1`, `sparge_050_r1`, `sparge_025_r1`, one row each,
  made by `grid.py`.
- `psnr.py`, `psnr.txt`: per-frame PSNR of each video against `sdpa_r1.mp4`.
- `bench_sparge_attn.json`, `logs/bench.txt`: `benchmarks/kernels/bench_sparge_attn.py --device cuda:0
  --topks 0.1,0.25,0.5,0.75,1.0 --warmup 5 --iters 20 --rounds 3`.
- `logs/*_r?.log`: raw logs of the ten end-to-end runs. Each starts with the commit, the GPU index and the attention
  config, and reports generation time and peak reserved GPU memory. `logs/run.sh` and `logs/all.sh` are the driver
  scripts, run as `HIP_VISIBLE_DEVICES=4 bash all.sh` inside the test container.
- `logs/tests_diffusion_attention_*.log`: `pytest tests/diffusion/attention -q` at the head commit and at the base
  commit `4bf204870361fbeea2f49d9a5816e4c7d77fed5f` in the same environment.
- Kernel under test: `kernels-community/ck-sparge-attn` built from
  https://github.com/Yanxing-Shi/kernels-community/commit/4dc00634e263f39be85555b045f49fe9893b982e
  (Composable Kernel sources at ROCm/rocm-libraries commit `d5d848b8e8ed681eee8e2747a26c2ec7131d1457`), loaded
  through `LOCAL_KERNELS`.

User and host names are rewritten in the logs and scripts.
