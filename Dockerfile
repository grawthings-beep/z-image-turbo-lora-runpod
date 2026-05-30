# Optional baked image for Z-Image Turbo LoRA training (Ostris AI-Toolkit).
# The setup.sh path is simpler/more flexible; this is for users who want a
# pre-built container. Published to GHCR by .github/workflows/build.yml.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    AI_TOOLKIT_DIR=/opt/ai-toolkit \
    WORKSPACE=/workspace/z-image-turbo-lora \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs ffmpeg libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/* && \
    git lfs install

# Install AI-Toolkit + dependencies (includes a diffusers build with Z-Image support).
RUN git clone https://github.com/ostris/ai-toolkit.git ${AI_TOOLKIT_DIR} && \
    cd ${AI_TOOLKIT_DIR} && \
    git submodule update --init --recursive && \
    python -m pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install hf_transfer pyyaml

# Repo scripts + reference config.
COPY scripts/ /opt/z-image-turbo-lora/scripts/
COPY config/  /opt/z-image-turbo-lora/config/
RUN chmod +x /opt/z-image-turbo-lora/scripts/*.sh

WORKDIR ${AI_TOOLKIT_DIR}
CMD ["/bin/bash"]
