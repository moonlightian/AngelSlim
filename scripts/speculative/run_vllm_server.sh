export MODEL_NAME="qwen3d6_35b_a3b"
export MODEL_LOCAL_PATH="/mlx_devbox/users/jinyibo.kim/playground/models/qwen3d5_35b_a3b"
export GPU_NUM=4

# Start vLLM server

cmd="vllm serve ${MODEL_LOCAL_PATH} --port 6000"
echo $cmd
eval $cmd
