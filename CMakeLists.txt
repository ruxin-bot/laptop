cmake_minimum_required(VERSION 3.0.2)
project(yolo26_detection)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  cv_bridge
  livox_ros_driver2
  message_generation
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs sensor_msgs cv_bridge livox_ros_driver2
)

catkin_install_python(PROGRAMS
  scripts/yolo26_seg_node.py
  scripts/livox_to_pointcloud2.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
