#!/bin/bash
# usage: run.sh <tag> [attention-config-json]   (inside vllm-omni-test-container)
source /home/user/build-sparge/omni_env.sh
export LOCAL_KERNELS=kernels-community/ck-sparge-attn=/home/user/build-sparge/hub312_q3/pkg/ck_sparge_attn
cd /home/user/build-sparge/e2e_q8; export VLLM_LOGGING_LEVEL=DEBUG
extra=(); [ -n "$2" ] && extra=(--diffusion-attention-config "$2")
{ echo "vllm-omni commit: $(git -C /home/user/vllm-omni rev-parse HEAD)"; echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"; echo "attention config: ${2:-<none, platform default>}"; } > $1.log
python3 /home/user/vllm-omni/examples/offline_inference/text_to_video/text_to_video.py \
  --model /home/user/models/Wan2.1-T2V-1.3B-Diffusers --height 480 --width 832 --num-frames 81 \
  --num-inference-steps 50 --seed 42 --output $1.mp4 "${extra[@]}" >> $1.log 2>&1
echo "$1: $(grep -o 'Total generation time: [0-9.]* seconds' $1.log) $(grep -o 'peak GPU memory (reserved): [0-9.]* MiB' $1.log) $(grep -c 'Traceback' $1.log) tracebacks"
