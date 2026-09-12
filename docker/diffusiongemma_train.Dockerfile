FROM vllm/vllm-openai:v0.28.0

# Keep the serving image's verified Torch/Transformers/CUDA stack unchanged.
# These two packages provide LoRA and streaming access to the NVARC parquet.
RUN python3 -m pip install --no-deps peft==0.20.0 pyarrow==25.0.1

WORKDIR /work
