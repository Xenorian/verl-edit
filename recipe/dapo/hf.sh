python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /dev/shm/ckpts/DAPO-Qwen2.5-1.5B-Instruct/DAPO-Qwen2.5-1.5B-Instruct/global_step_50/actor \
    --target_dir /root/autodl-tmp/global_step_50/actor/huggingface