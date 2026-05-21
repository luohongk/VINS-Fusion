FROM ros:noetic-perception

ENV CERES_VERSION="1.14.0"
ENV CATKIN_WS=/root/catkin_ws

      # set up thread number for building
RUN   if [ "x$(nproc)" = "x1" ] ; then export USE_PROC=1 ; \
      else export USE_PROC=$(($(nproc)/2)) ; fi && \
      apt-get update && apt-get install -y \
      git \
      cmake \
      libatlas-base-dev \
      libeigen3-dev \
      libgoogle-glog-dev \
      libsuitesparse-dev \
      python3-catkin-tools \
      ros-${ROS_DISTRO}-cv-bridge \
      ros-${ROS_DISTRO}-image-transport \
      ros-${ROS_DISTRO}-message-filters \
      ros-${ROS_DISTRO}-tf \
      ros-${ROS_DISTRO}-rviz && \
      rm -rf /var/lib/apt/lists/* && \
      # Build and install Ceres (1.14.0 - last C++11 compatible version)
      git clone https://ceres-solver.googlesource.com/ceres-solver && \
      cd ceres-solver && \
      git checkout tags/${CERES_VERSION} && \
      mkdir build && cd build && \
      cmake .. -DCMAKE_BUILD_TYPE=Release && \
      make -j${USE_PROC} install && \
      rm -rf ../../ceres-solver && \
      mkdir -p $CATKIN_WS/src/VINS-Fusion/

# Copy VINS-Fusion
COPY ./ $CATKIN_WS/src/VINS-Fusion/
# use the following line if you only have this dockerfile
# RUN git clone https://github.com/HKUST-Aerial-Robotics/VINS-Fusion.git

# Patch for OpenCV 4 compatibility (Noetic uses OpenCV 4.2+)
# Covers both .cpp and .cc files
RUN cd $CATKIN_WS/src/VINS-Fusion && \
    # --- Color conversion macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_GRAY2RGB/cv::COLOR_GRAY2RGB/g' \
      -e 's/CV_RGB2GRAY/cv::COLOR_RGB2GRAY/g' \
      -e 's/CV_BGR2GRAY/cv::COLOR_BGR2GRAY/g' \
      -e 's/CV_GRAY2BGR/cv::COLOR_GRAY2BGR/g' \
      -e 's/CV_BGR2RGB/cv::COLOR_BGR2RGB/g' \
      {} + && \
    # --- Image read macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_LOAD_IMAGE_GRAYSCALE/cv::IMREAD_GRAYSCALE/g' \
      -e 's/CV_LOAD_IMAGE_COLOR/cv::IMREAD_COLOR/g' \
      -e 's/CV_LOAD_IMAGE_UNCHANGED/cv::IMREAD_UNCHANGED/g' \
      {} + && \
    # --- Morphology shape macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_SHAPE_CROSS/cv::MORPH_CROSS/g' \
      -e 's/CV_SHAPE_RECT/cv::MORPH_RECT/g' \
      -e 's/CV_SHAPE_ELLIPSE/cv::MORPH_ELLIPSE/g' \
      {} + && \
    # --- Calibration flag macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_CALIB_CB_NORMALIZE_IMAGE/cv::CALIB_CB_NORMALIZE_IMAGE/g' \
      -e 's/CV_CALIB_CB_FAST_CHECK/cv::CALIB_CB_FAST_CHECK/g' \
      -e 's/CV_CALIB_CB_ADAPTIVE_THRESH/cv::CALIB_CB_ADAPTIVE_THRESH/g' \
      -e 's/CV_CALIB_CB_FILTER_QUADS/cv::CALIB_CB_FILTER_QUADS/g' \
      {} + && \
    # --- TermCriteria macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_TERMCRIT_EPS/cv::TermCriteria::EPS/g' \
      -e 's/CV_TERMCRIT_ITER/cv::TermCriteria::MAX_ITER/g' \
      {} + && \
    # --- Threshold macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_ADAPTIVE_THRESH_MEAN_C/cv::ADAPTIVE_THRESH_MEAN_C/g' \
      -e 's/CV_THRESH_BINARY_INV/cv::THRESH_BINARY_INV/g' \
      -e 's/CV_THRESH_BINARY/cv::THRESH_BINARY/g' \
      {} + && \
    # --- Contour macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_RETR_CCOMP/cv::RETR_CCOMP/g' \
      -e 's/CV_CHAIN_APPROX_SIMPLE/cv::CHAIN_APPROX_SIMPLE/g' \
      {} + && \
    # --- Font / drawing macros --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec sed -i \
      -e 's/CV_FONT_HERSHEY_SIMPLEX/cv::FONT_HERSHEY_SIMPLEX/g' \
      -e 's/CV_AA/cv::LINE_AA/g' \
      -e 's/CV_FILLED/cv::FILLED/g' \
      {} + && \
    # --- CV_RGB() macro: add legacy header where used --- \
    find . \( -name "*.cpp" -o -name "*.cc" \) -exec grep -l 'CV_RGB(' {} + | \
      xargs -r sed -i '1i #include <opencv2/imgproc/imgproc_c.h>'

# Build VINS-Fusion
WORKDIR $CATKIN_WS
ENV TERM xterm
ENV PYTHONIOENCODING UTF-8
RUN catkin config \
      --extend /opt/ros/$ROS_DISTRO \
      --cmake-args \
        -DCMAKE_BUILD_TYPE=Release && \
    catkin build && \
    sed -i '/exec "$@"/i \
            source "/root/catkin_ws/devel/setup.bash"' /ros_entrypoint.sh
