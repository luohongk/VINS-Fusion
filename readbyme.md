在docker中使用

docker build -f docker/Dockerfile -t ros:vins-fusion-noetic .

或者：

docker pull??

# 允许 X11 显示

  xhost +local:docker


# rviz卡住不显示：
sudo lsof -i :11311
sudo kill -9 2707649（差出来占用的id）



# 交互式运行

```
  xhost +local:root && \
  docker run -it \
    --network=host \
    --privileged \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -v /home/lhk/workspace/VINS-Fusion:/root/catkin_ws/src/VINS-Fusion \
    -v /home/lhk/data:/data \
    --name vins_fusion_work \
    -w /root/catkin_ws \
    ros:vins-fusion-noetic

```

  进入后测试

# 容器内

apt-get update && apt-get install -y ros-noetic-rviz
apt install -y x11-xserver-utils

source /opt/ros/noetic/setup.bash
rm -rf build devel
catkin_make

```
source ~/catkin_ws/devel/setup.bash
source /opt/ros/noetic/setup.bash
```

# 跑 EuRoC 双目+IMU 示例

终端1：

source ~/catkin_ws/devel/setup.bash

roslaunch vins vins_rviz.launch

终端2：

source ~/catkin_ws/devel/setup.bash

rosrun vins vins_node src/VINS-Fusion/config/euroc/euroc_stereo_imu_config.yaml


终端3：

source ~/catkin_ws/devel/setup.bash

rosrun vins vins_node src/VINS-Fusion/config/euroc/euroc_stereo_imu_config.yaml



终端4：

source ~/catkin_ws/devel/setup.bash

rosbag play /data/MH_03_medium.bag

# 跑 自己的鱼眼双目+IMU 示例

终端1：

source ~/catkin_ws/devel/setup.bash

roslaunch vins vins_rviz.launch

终端2：

source ~/catkin_ws/devel/setup.bash

rosrun vins vins_node /root/catkin_ws/src/VINS-Fusion/my_fisheye_stereo/fisheye_stereo_imu_config.yaml


终端3：

source ~/catkin_ws/devel/setup.bash

rosrun vins vins_node /root/catkin_ws/src/VINS-Fusion/my_fisheye_stereo/fisheye_stereo_imu_config.yaml



终端4：

source ~/catkin_ws/devel/setup.bash

rosbag play /data/Calibration/20260520-165452_vins.bag



# 跑 自己的鱼眼双目+IMU 示例,0.5倍降采样

终端1：

source ~/catkin_ws/devel/setup.bash

roslaunch vins vins_rviz.launch

终端2：

source ~/catkin_ws/devel/setup.bash

rosrun vins vins_node /root/catkin_ws/src/VINS-Fusion/my_fisheye_stereo/fisheye_stereo_imu_config_0_5.yaml


终端3：

source ~/catkin_ws/devel/setup.bash

rosrun loop_fusion loop_fusion_node /root/catkin_ws/src/VINS-Fusion/my_fisheye_stereo/fisheye_stereo_imu_config_0_5.yaml

终端4：

source ~/catkin_ws/devel/setup.bash

rosbag play /data/Calibration/20260527-190340_vins_0_5.bag



如果出现如下问题，那么需要在宿主机上执行命令：xhost +local:docker

![1779363511490](image/readbyme/1779363511490.png)
