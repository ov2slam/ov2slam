# OV²SLAM (RAL 2021) -- ROS Noetic / Ubuntu 20.04 image with a headless EuRoC demo.
#
# Build (from the repository root; JOBS = parallel make jobs):
#   docker build --progress=plain --build-arg JOBS=3 -t osrr/ov2slam__ov2slam:demo .
# Fetch EuRoC sequences in ASL format (only the needed inner zip is range-downloaded from the
# ETH Research Collection; V1_01_easy = 1.15 GB):
#   docker/fetch_euroc.sh <data> V1_01_easy
# Run the demo (stereo OV²SLAM, "accurate" parameters as in the paper, loop closing on; the
# sequence is converted to a rosbag once and played in real time, 20 Hz; then ATE vs ground truth):
#   docker run --rm --name osrr_ov2slam --user $(id -u):$(id -g) -v <data>:/data osrr/ov2slam__ov2slam:demo
#   (the image user is non-root; --user makes the mounted <data> writable for bags and results)
#   (args: sequence names, default V1_01_easy; env: MODE=stereo|mono, PRESET=accurate|average|fast,
#    RATE=1.0, OUT=/data/out)
#
# Note: CMakeLists.txt compiles OV²SLAM with -march=native, so Ceres and OpenGV are built with
# -march=native too (as build_thirdparty.sh does); the image is tuned to the CPU it was built on.
FROM ros:noetic-perception-focal

ARG JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates \
      libeigen3-dev libgoogle-glog-dev libgflags-dev libatlas-base-dev libsuitesparse-dev \
      libopencv-contrib-dev libboost-system-dev libboost-filesystem-dev \
      ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-image-transport ros-noetic-tf \
      ros-noetic-rosbag python3-numpy python3-opencv \
    && rm -rf /var/lib/apt/lists/*

# Optional OpenGV (the paper's results were obtained with it), pinned, built with -march=native
RUN git clone https://github.com/laurentkneip/opengv /opt/opengv \
    && git -C /opt/opengv checkout 91f4b19c73450833a40e463ad3648aae80b3a7f3 \
    && cmake -S /opt/opengv -B /opt/opengv/build -DCMAKE_BUILD_TYPE=Release \
    && make -C /opt/opengv/build -j"${JOBS}" install \
    && rm -rf /opt/opengv

# Ubuntu's libopencv-contrib-dev has no xfeatures2d, which CMakeLists.txt requires by default
# (WITH_OPENCV_CONTRIB ON: BRIEF descriptors, as in the paper). Build the same OpenCV version as
# ROS Noetic's (4.2.0) with contrib, restricted to the modules OV²SLAM uses, into /usr/local.
RUN git clone --depth 1 -b 4.2.0 https://github.com/opencv/opencv /opt/cv \
    && git clone --depth 1 -b 4.2.0 https://github.com/opencv/opencv_contrib /opt/cv_contrib \
    && cmake -S /opt/cv -B /opt/cv/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
         -DOPENCV_EXTRA_MODULES_PATH=/opt/cv_contrib/modules \
         -DBUILD_LIST=core,imgproc,imgcodecs,highgui,features2d,flann,calib3d,video,xfeatures2d \
         -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
         -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF -DWITH_CUDA=OFF -DOPENCV_ENABLE_NONFREE=OFF \
    && make -C /opt/cv/build -j"${JOBS}" install && ldconfig \
    && rm -rf /opt/cv /opt/cv_contrib

# Only the upstream sources (so that editing docker/ does not invalidate the build cache)
COPY CMakeLists.txt package.xml ov2slam_visualization.rviz /catkin_ws/src/ov2slam/
COPY include /catkin_ws/src/ov2slam/include
COPY src /catkin_ws/src/ov2slam/src
COPY parameters_files /catkin_ws/src/ov2slam/parameters_files
COPY Thirdparty /catkin_ws/src/ov2slam/Thirdparty
WORKDIR /catkin_ws/src/ov2slam

# Same steps as build_thirdparty.sh (obindex2, ibow_lcd, Sophus, Ceres 2.0 with -march=native),
# with a configurable number of jobs
RUN set -e; T=/catkin_ws/src/ov2slam/Thirdparty; \
    for L in obindex2 ibow_lcd; do \
      cmake -S "$T/$L" -B "$T/$L/build" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/usr/local/lib/cmake/opencv4; \
      make -C "$T/$L/build" -j"${JOBS}"; \
    done; \
    cmake -S "$T/Sophus" -B "$T/Sophus/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$T/Sophus/install" -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF; \
    make -C "$T/Sophus/build" -j"${JOBS}" install; \
    cmake -S "$T/ceres-solver" -B "$T/ceres-solver/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 \
      -DCMAKE_CXX_FLAGS="-march=native" -DCMAKE_INSTALL_PREFIX="$T/ceres-solver/install" \
      -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_BENCHMARKS=OFF; \
    make -C "$T/ceres-solver/build" -j"${JOBS}" install; \
    rm -rf "$T/ceres-solver/build"

RUN . /opt/ros/noetic/setup.sh && cd /catkin_ws \
    && catkin_make -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/usr/local/lib/cmake/opencv4 -j"${JOBS}" --pkg ov2slam

COPY docker/run_demo.sh docker/asl_to_bag.py docker/eval_ate.py /opt/demo/

RUN useradd -m -u 1000 slam && mkdir -p /data && chown slam /data
USER slam
WORKDIR /home/slam
ENTRYPOINT ["/opt/demo/run_demo.sh"]
CMD ["V1_01_easy"]
