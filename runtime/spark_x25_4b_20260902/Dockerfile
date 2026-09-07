# syntax=docker/dockerfile:1.7
#
# This is an overlay image.  The build script first builds the pinned vLLM
# source tree at VLLM_COMMIT with the upstream `vllm-openai` target, then uses
# this file to install the pinned Spark plugin without dependency resolution.
# It deliberately never derives from the preserved vllm/vllm-openai:v0.27.1
# production image.

ARG VLLM_BASE_IMAGE
FROM ${VLLM_BASE_IMAGE}

ARG VLLM_COMMIT
ARG SPARK_PLUGIN_COMMIT

LABEL org.opencontainers.image.title="Spark-X2.5 vLLM isolated runtime" \
      org.opencontainers.image.source="https://github.com/XHToken/Spark-X2.5" \
      org.opencontainers.image.revision="${VLLM_COMMIT}" \
      io.xhtoken.spark.plugin-revision="${SPARK_PLUGIN_COMMIT}" \
      io.xhtoken.spark.runtime-policy="isolated-from-qwen-production"

COPY Spark-plugin /opt/spark-plugin
COPY runtime/spark_plugin_cpu_smoke.py /opt/spark-runtime/spark_plugin_cpu_smoke.py

# The plugin declares an unpinned vllm dependency.  --no-deps is mandatory:
# the base image is the exact vLLM build produced by the first build stage.
RUN if command -v uv >/dev/null 2>&1; then \
      uv pip install --system --no-deps --no-build-isolation -e /opt/spark-plugin; \
    else \
      python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/spark-plugin; \
    fi

# Registration and XML/KV -> OpenAI ToolCall conversion are CPU-only checks.
# The override is scoped to this build layer; it is not a default serving
# environment variable and is not used to mask an in-tree architecture.
RUN VLLM_PLUGINS=spark2_5 SPARK2_5_PLUGIN_OVERRIDE=1 \
    python3 /opt/spark-runtime/spark_plugin_cpu_smoke.py

ENV VLLM_PLUGINS=spark2_5
ENV SPARK2_5_PLUGIN_OVERRIDE=1
ENTRYPOINT ["vllm", "serve"]
