#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# Use the wheelchair ROS domain unless the caller explicitly chose another one.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"

# โหลด ROS 2 environment ถ้ามี
if [ -f "/opt/ros/humble/setup.bash" ]; then
  source /opt/ros/humble/setup.bash
elif [ -f "/opt/ros/jazzy/setup.bash" ]; then
  source /opt/ros/jazzy/setup.bash
fi

if [ -f "$HOME/ros2_ws/install/setup.bash" ]; then
  source "$HOME/ros2_ws/install/setup.bash"
fi

echo "=================================================="
echo " Starting Suona Spatial Audio Bridge (#NUC 29)"
echo "=================================================="
python3 ros2_spatial_audio_bridge.py
