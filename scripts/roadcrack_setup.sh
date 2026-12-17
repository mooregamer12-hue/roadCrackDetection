source ~/roadcrack_venv/bin/activate

export LD_LIBRARY_PATH="$(find "$VIRTUAL_ENV/lib" -type d -path '*/nvidia/*/lib' | paste -sd: -):/usr/lib/wsl/lib"

export PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin:$PATH"

export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CUDNN_WORKSPACE_LIMIT_IN_MB=512
export TF_CUDNN_USE_AUTOTUNE=0

cd "/mnt/e/uni project alisher1"
