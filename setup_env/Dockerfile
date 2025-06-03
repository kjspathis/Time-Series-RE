# Accept base image and GPU flag as build arguments
ARG BASE_IMAGE=python:3.10-slim
ARG USE_GPU=false
FROM ${BASE_IMAGE}

# Set build args again inside the build stage
ARG USE_GPU

# Set the working directory
#WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    wget \
    vim \
    nano \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install \
    numpy \
    pandas \
    matplotlib \
    seaborn \
    scikit-learn \
    statsmodels \
    xgboost \
    lightgbm \
    catboost \
    prophet \
    tensorflow \
    torch \
    torchvision \
    torchaudio \
    timesfm \
    pytorch-lightning \
    keras \
    opencv-python-headless \
    wandb \
    jupyterlab \
    notebook \
    ipywidgets \
    tqdm \
    datasets \
    nyisotoolkit

# Conditionally install JAX
RUN if [ "$USE_GPU" = "true" ]; then \
        pip install --upgrade "jax[cuda11_cudnn82]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html ; \
    else \
        pip install --upgrade "jax[cpu]" ; \
    fi

# Set default command
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--allow-root"]
