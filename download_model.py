# from huggingface_hub import snapshot_download

# model_path = snapshot_download(
#     repo_id="meta-llama/Llama-2-7b-chat-hf",
#     local_dir="./Llama-2-7b-chat-hf"
# )

# print("Model downloaded to:", model_path)

import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

for attempt in range(20):
    try:
        model_path = snapshot_download(
            repo_id="lmsys/vicuna-7b-v1.3",
            local_dir="./vicuna-7b-v1.3",
            max_workers=4,
            # token="hf_xxx",  # optional, see below
        )
        print("Model downloaded to:", model_path)
        break
    except Exception as e:
        print(f"Attempt {attempt + 1} failed: {e.__class__.__name__}. Retrying in 60s...")
        time.sleep(60)