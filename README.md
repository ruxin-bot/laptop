# yolo26_detection

ROS 1 Noetic package for YOLO26 segmentation based dynamic LiDAR filtering on a Livox Mid-360S dataset. The package can run in two modes:

- Detection preview only: YOLO image visualization plus raw/filtered LiDAR views.
- FAST-LIVO2 integration: FAST-LIVO2 consumes `/livox/lidar_filtered` through a node-local remap while keeping the verified `fast_livo/mapping_mid360s.launch` parameter chain intact.

## Data Assumptions

The default launch files match the current Mid-360S bag:

| Topic | Type | Purpose |
| --- | --- | --- |
| `/csi_camera/image_raw` | `sensor_msgs/Image` | IMX219 image input, `bgr8`, 1280x720 |
| `/livox/lidar` | `livox_ros_driver2/CustomMsg` | Raw Livox point cloud |
| `/livox/imu` | `sensor_msgs/Imu` | FAST-LIVO2 IMU input |

Default files:

| Path | Purpose |
| --- | --- |
| `/home/rain/yolo26n-seg.pt` | YOLO segmentation model |
| `/media/rain/jetson-data/bags/raw_20260524_165817.bag` | Raw bag used by launch defaults |
| `fast_livo/config/mid360s.yaml` | Verified FAST-LIVO2 Mid-360S config |
| `fast_livo/config/camera_imx219.yaml` | Verified FAST-LIVO2 camera config |

## Build

From the catkin workspace:

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

Python runtime dependencies are not managed by catkin:

```bash
python3 -m pip install ultralytics torch opencv-python numpy
```

## Recommended Commands

Preview YOLO filtering without SLAM:

```bash
roslaunch yolo26_detection play_with_detection.launch rviz:=true play_bag:=true device:=auto
```

Use an already running bag instead:

```bash
roslaunch yolo26_detection play_with_detection.launch rviz:=true play_bag:=false device:=auto
```

Run YOLO filtering into FAST-LIVO2:

```bash
roslaunch yolo26_detection yolo26_fastlivo2_filtered.launch \
  use_filtered_lidar:=true play_bag:=true use_sim_time:=true device:=auto
```

Use an external `rosbag play` process:

```bash
roslaunch yolo26_detection yolo26_fastlivo2_filtered.launch \
  use_filtered_lidar:=true play_bag:=false use_sim_time:=true device:=auto
rosbag play /media/rain/jetson-data/bags/raw_20260524_165817.bag --clock
```

Verify the original FAST-LIVO2 path without filtering:

```bash
roslaunch fast_livo mapping_mid360s.launch
```

If a previous bag launch left simulated time enabled in the current ROS master:

```bash
rosparam set /use_sim_time false
```

## Important Launch Arguments

| Argument | Default | Notes |
| --- | --- | --- |
| `use_filtered_lidar` | `true` | Only in `yolo26_fastlivo2_filtered.launch`; remaps FAST-LIVO2 `/livox/lidar` to `/livox/lidar_filtered` |
| `use_sim_time` | `false` | Set `true` only when playing a bag with `--clock` |
| `play_bag` | `false` | Set `true` to let the launch file start `rosbag play` |
| `conf_threshold` | `0.5` | YOLO confidence threshold |
| `inference_every_n` | `2` | Run YOLO on every Nth image frame |
| `device` | `auto` | Uses CUDA if available, otherwise CPU |
| `imgsz` | `640` | YOLO inference image size |
| `time_tolerance` | `0.15` | Max image-LiDAR timestamp gap used for mask filtering |

Example with lower confidence:

```bash
roslaunch yolo26_detection yolo26_fastlivo2_filtered.launch \
  use_filtered_lidar:=true play_bag:=true use_sim_time:=true conf_threshold:=0.25
```

## Published Topics

| Topic | Type | Notes |
| --- | --- | --- |
| `/livox/lidar_filtered` | `livox_ros_driver2/CustomMsg` | LiDAR after dynamic point removal, or passthrough when no dynamic mask is available |
| `/livox/lidar_raw_pc2` | `sensor_msgs/PointCloud2` | RViz conversion of raw Livox messages |
| `/livox/lidar_filtered_pc2` | `sensor_msgs/PointCloud2` | RViz conversion of filtered Livox messages |
| `/yolo26/visualization` | `sensor_msgs/Image` | Preview image; publishes the latest camera frame and overlays YOLO results when inference completes |
| `/yolo26/masks` | `sensor_msgs/Image` | Dynamic object mask; often black when no dynamic class is detected |
| `/yolo26/detections` | `std_msgs/String` | JSON detection summary |

FAST-LIVO2 publishes the usual outputs when SLAM is active:

```bash
/cloud_registered
/aft_mapped_to_init
/path
/tf
```

## Diagnostics

Check that filtering is alive:

```bash
rostopic hz /yolo26/visualization
rostopic hz /livox/lidar_filtered
```

Check that FAST-LIVO2 is consuming filtered LiDAR:

```bash
rostopic hz /cloud_registered
rosrun tf tf_echo camera_init aft_mapped
```

Check current simulated time setting:

```bash
rosparam get /use_sim_time
```

Only one `/yolo26_lidar_filter` node can run at a time. Do not run `play_with_detection.launch` and `yolo26_fastlivo2_filtered.launch` together unless one of them is modified to use a different node name.

## Implementation Notes

- The filtering node subscribes to `/csi_camera/image_raw` and `/livox/lidar`.
- If no dynamic class is detected, or no recent mask is available, the node passes the original Livox message through unchanged.
- FAST-LIVO2 integration does not edit `fast_livo/config/mid360s.yaml`; it uses a ROS remap scoped to `laserMapping`.
- `/yolo26/visualization` intentionally publishes a camera-frame fallback so RViz does not appear black while YOLO inference is slow.
