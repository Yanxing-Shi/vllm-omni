#!/bin/bash
# usage: HIP_VISIBLE_DEVICES=<gpu> bash all.sh   (inside the vllm-omni test container)
cd /home/user/build-sparge/e2e_q7
sp() { echo '{"per_role":{"self":{"backend":"SPARGE_ATTN","sparge":{"topk":'$1'}},"cross":{"backend":"TORCH_SDPA"}}}'; }
for r in 1 2; do
  bash run.sh default_r$r
  bash run.sh sdpa_r$r '{"default":{"backend":"TORCH_SDPA"}}'
  bash run.sh sparge_100_r$r "$(sp 1.0)"
  bash run.sh sparge_050_r$r "$(sp 0.5)"
  bash run.sh sparge_025_r$r "$(sp 0.25)"
done
source /home/user/build-sparge/omni_env.sh
export LOCAL_KERNELS=kernels-community/ck-sparge-attn=/home/user/build-sparge/hub312_q2/pkg/ck_sparge_attn
python3 psnr.py default_r1 default_r2 sdpa_r2 sparge_100_r1 sparge_100_r2 sparge_050_r1 sparge_050_r2 sparge_025_r1 sparge_025_r2 | tee psnr.txt
python3 grid.py grid.png sdpa_r1 sparge_100_r1 sparge_050_r1 sparge_025_r1
md5sum *.mp4 > md5.txt
{ echo "vllm-omni commit: $(git -C /home/user/vllm-omni rev-parse HEAD)"; echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"; cd /home/user/vllm-omni && python benchmarks/kernels/bench_sparge_attn.py --device cuda:0 --topks 0.1,0.25,0.5,0.75,1.0 --warmup 5 --iters 20 --rounds 3 2>&1; } > /home/user/build-sparge/e2e_q7/bench.txt
cp /home/user/vllm-omni/benchmarks/kernels/results/bench_sparge_attn.json /home/user/build-sparge/e2e_q7/
tail -9 /home/user/build-sparge/e2e_q7/bench.txt
echo ALL_DONE
