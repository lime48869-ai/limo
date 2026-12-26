#!/bin/bash
# ============================================================
# LIMO 居家健康监护机器人 - Jetson Nano 环境配置脚本
# 适用：Ubuntu 18.04 + ROS Melodic + Jetson Nano 4GB
# 用法：chmod +x setup_nano.sh && ./setup_nano.sh
# ============================================================

set -e
set -o pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_DIR="$HOME/agilex_ws/src/limo_ros/limo_home_guard"

echo "=========================================="
echo " LIMO Home Guard - 环境配置"
echo "=========================================="

# ---------- 1. 系统更新 ----------
echo "[1/7] 系统更新..."
sudo apt-get update
sudo apt-get upgrade -y

# ---------- 2. ROS 依赖 ----------
echo "[2/7] 安装 ROS 依赖包..."
sudo apt-get install -y \
    ros-melodic-explore-lite \
    ros-melodic-move-base \
    ros-melodic-amcl \
    ros-melodic-map-server \
    ros-melodic-costmap-2d \
    ros-melodic-dwa-local-planner \
    ros-melodic-teb-local-planner \
    ros-melodic-cartographer-ros \
    ros-melodic-robot-pose-ekf \
    ros-melodic-navfn \
    ros-melodic-dynamic-reconfigure \
    ros-melodic-tf2-msgs \
    ros-melodic-visualization-msgs \
    ros-melodic-cv-bridge \
    ros-melodic-image-transport \
    ros-melodic-rqt-graph \
    ros-melodic-rqt-tf-tree \
    ros-melodic-tf2-ros \
    ros-melodic-navigation \
    python3-catkin-pkg \
    python3-rospkg \
    python3-yaml \
    python3-numpy

# ---------- 3. Python3 ROS 支持 ----------
echo "[3/7] 配置 Python3 ROS 环境..."
# ROS Melodic 默认 Python2，需要为 Python3 安装 rospy
sudo apt-get install -y python3-pip python3-dev
pip3 install --upgrade pip

# 安装 rospy for Python3 (通过 catkin 构建或使用系统包)
# 注意：ROS Melodic 的 rospy 可以直接在 python3 下 import（纯Python）
# 但需要设置 PYTHONPATH
echo 'export PYTHONPATH=/opt/ros/melodic/lib/python2.7/dist-packages:$PYTHONPATH' >> ~/.bashrc

# ---------- 4. YOLOv8 / Ultralytics ----------
echo "[4/7] 安装 YOLOv8 (ultralytics)..."
# Jetson Nano 需要特殊处理：先安装 PyTorch
# 参考：https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
pip3 install --no-cache-dir ultralytics

# 模型统一放在包根 models/coco；复制项目时连同模型一起部署。
mkdir -p "$PROJECT_DIR/models/coco"
if [ ! -f "$PROJECT_DIR/models/coco/yolov8n.pt" ]; then
    echo "下载 YOLOv8n 模型..."
    wget -q -O "$PROJECT_DIR/models/coco/yolov8n.pt" https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
fi

# ---------- 5. 科学计算库 ----------
echo "[5/7] 安装科学计算库..."
pip3 install scipy opencv-python-headless

# ---------- 6. 复制项目到工作空间 ----------
echo "[6/7] 部署项目到 ROS 工作空间..."
mkdir -p "$TARGET_DIR"
if [ "$PROJECT_DIR" != "$(cd "$TARGET_DIR" && pwd)" ]; then
    cp -a "$PROJECT_DIR/." "$TARGET_DIR/"
    echo "包根内容已复制到 $TARGET_DIR（不是 scripts 子目录）"
fi

# 设置脚本可执行权限
chmod +x "$TARGET_DIR"/src/*.py
chmod +x "$TARGET_DIR"/scripts/*.py

# ---------- 7. 编译 ----------
echo "[7/7] 编译 ROS 工作空间..."
source /opt/ros/melodic/setup.bash
cd ~/agilex_ws
catkin_make -DCATKIN_WHITELIST_PACKAGES=""
source devel/setup.bash

# 写入环境变量
grep -q 'source ~/agilex_ws/devel/setup.bash' ~/.bashrc || \
    echo 'source ~/agilex_ws/devel/setup.bash' >> ~/.bashrc

echo ""
echo "=========================================="
echo " 配置完成！"
echo "=========================================="
echo "下一步："
echo "  1. source ~/.bashrc"
echo "  2. 阶段0自动建图：roslaunch limo_home_guard 01_auto_explore.launch"
echo "  3. 阶段1基础巡检：roslaunch limo_home_guard 02_patrol_base.launch"
echo "=========================================="
