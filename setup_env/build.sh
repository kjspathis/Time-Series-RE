#!/bin/bash

# Check for NVIDIA GPU support
if command -v nvidia-smi > /dev/null 2>&1; then
    echo "GPU detected. Using nvidia/cuda image."
    BASE_IMAGE="nvidia/cuda:11.2.2-cudnn8-runtime-ubuntu20.04"
    USE_GPU="true"
else
    echo "No GPU detected. Using minimal Python image."
    BASE_IMAGE="python:3.10-slim"
    USE_GPU="false"
fi

# Build the Docker image
docker build \
    --build-arg BASE_IMAGE=$BASE_IMAGE \
    --build-arg USE_GPU=$USE_GPU \
    -t timeseries .
