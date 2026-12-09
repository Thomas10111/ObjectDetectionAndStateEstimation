# ROS 2 Lyrical for the Jetson Orin, with Zenoh as the middleware.
#
# Build and run on the Orin with docker/run_orin.sh. Why Zenoh and shared
# memory: docs/rmw_comparison.md.
FROM ros:lyrical-perception

# ackermann_msgs and onnxruntime: the driving policy node (odse_driving).
# vision_msgs: the YOLO and target nodes (/detections).
# rtabmap-*: RTAB-Map SLAM, core packages only (the meta package rtabmap-ros
# also pulls in Nav2, Gazebo and the demos).
# gdb, linux-perf: profiling the nodes (perf record -g -p <pid>).
# Ubuntu's onnxruntime package runs on the CPU and works with the system
# Python that rclpy uses, so no venv is needed here.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ros-lyrical-rmw-zenoh-cpp \
        ros-lyrical-ackermann-msgs \
        ros-lyrical-vision-msgs \
        python3-onnxruntime \
        ros-lyrical-rtabmap-slam \
        ros-lyrical-rtabmap-odom \
        ros-lyrical-rtabmap-launch \
        ros-lyrical-rtabmap-util \
        ros-lyrical-rtabmap-viz \
        ros-lyrical-rtabmap-rviz-plugins \
        gdb \
        linux-perf \
    && rm -rf /var/lib/apt/lists/*

# CUDA runtime and TensorRT for object detection on the GPU (package yolo_trt).
# From NVIDIA's Jetson repository, pinned to the host's JetPack versions (CUDA 13.2,
# TensorRT 10.16): the repository also has TensorRT 11 for CUDA 13.4, which does not
# match the host's driver. libnvinfer10 alone is 3 GB (GPU code for all GPUs).
# libnvinfer-dev is skipped (3.4 GB, mostly a static library): only the headers and
# the link names are needed. The container gets the GPU driver from the NVIDIA
# runtime with --device nvidia.com/gpu=all (run_orin.sh).
# NVIDIA's signing key for that repository, downloaded at build time and checked
# against its SHA-256 (key fingerprint 3C6D1FF3100C8C3ABB0869C0E6543461A9996195).
ADD https://repo.download.nvidia.com/jetson/jetson-ota-public.asc /tmp/jetson-ota-public.asc
ARG TRT_VERSION=10.16.2.10-1+cuda13.2
RUN echo "576f852981855e5c6cfb9b625ffb51b984ca451f1181b2e70435b005034fad55  /tmp/jetson-ota-public.asc" | sha256sum -c - \
    && install -m 644 /tmp/jetson-ota-public.asc /etc/apt/trusted.gpg.d/jetson-ota-public.asc \
    && rm /tmp/jetson-ota-public.asc \
    && echo "deb https://repo.download.nvidia.com/jetson/common r39.2 main" > /etc/apt/sources.list.d/nvidia-jetson.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-cudart-dev-13-2 \
        libnvinfer10=${TRT_VERSION} \
        libnvinfer-headers-dev=${TRT_VERSION} \
        libnvonnxparsers10=${TRT_VERSION} \
    && cd /tmp && apt-get download libnvonnxparsers-dev=${TRT_VERSION} \
    && dpkg-deb -x libnvonnxparsers-dev_*.deb onnx-dev \
    && cp onnx-dev/usr/include/aarch64-linux-gnu/NvOnnx*.h /usr/include/aarch64-linux-gnu/ \
    && rm -rf onnx-dev libnvonnxparsers-dev_*.deb \
    && ln -sf libnvinfer.so.10 /usr/lib/aarch64-linux-gnu/libnvinfer.so \
    && ln -sf libnvonnxparser.so.10 /usr/lib/aarch64-linux-gnu/libnvonnxparser.so \
    && rm -rf /var/lib/apt/lists/*

# cuda_runtime_api.h includes crt/host_defines.h from cuda-crt (1 MB). A separate
# step, so that changes here do not download the 2.3 GB TensorRT package again.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-crt-13-2 \
    && rm -rf /var/lib/apt/lists/*

ENV RMW_IMPLEMENTATION=rmw_zenoh_cpp
ENV ZENOH_CONFIG_OVERRIDE=transport/shared_memory/enabled=true

RUN echo 'source /opt/ros/lyrical/setup.bash' >> /root/.bashrc

COPY entrypoint.sh /odse_entrypoint.sh
RUN chmod +x /odse_entrypoint.sh
ENTRYPOINT ["/odse_entrypoint.sh"]
CMD ["bash"]
