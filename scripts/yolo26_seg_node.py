#!/usr/bin/env python3
"""
YOLO26-seg + LiDAR Dynamic Point Filter Node
=============================================
- 订阅 /csi_camera/image_raw → YOLO26-seg 推理 → 发布像素级 mask
- 订阅 /livox/lidar → 点云投影到图像 → 移除动态物体点 → 发布过滤后点云
- 输出: /livox/lidar_filtered (CustomMsg), /yolo26/masks (Image), /yolo26/visualization (Image)

标定参数: FAST-Calib 2026-05-16, IMX219 + Mid-360S
"""

import rospy
import numpy as np
import cv2
import threading
import time
import json
from collections import deque

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from livox_ros_driver2.msg import CustomMsg, CustomPoint

import torch
from ultralytics import YOLO

# ============================================================
# 相机内参 (IMX219, 1280x720, FAST-LIVO2 config/camera_imx219.yaml)
# ============================================================
FX = 1354.479925
FY = 1359.026564
CX = 631.303804
CY = 387.085655
K1 = 0.1364
K2 = -0.308116
P1 = 0.006983
P2 = 0.002327
IMAGE_W = 1280
IMAGE_H = 720

# ============================================================
# LiDAR → 相机 外参 (FAST-Calib, 2026-05-16, RMSE 12.7mm)
# T_cam_lidar: 将 LiDAR 坐标系下的点变换到相机坐标系
# ============================================================
T_CL = np.array([
    [-0.002314, -0.999932, -0.011422, -0.008761],
    [ 0.426698,  0.009342, -0.904346, -0.073746],
    [ 0.904391, -0.006966,  0.426647, -0.095027],
    [ 0.000000,  0.000000,  0.000000,  1.000000],
], dtype=np.float32)

# ============================================================
# COCO 动态类别 (需要从点云中移除)
# ============================================================
DYNAMIC_CLASSES = {
    0: 'person',
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    6: 'train',
    7: 'truck',
}

# 类别颜色 (BGR)
CLASS_COLORS = {
    0: (0, 0, 255),    # person - 红
    1: (0, 255, 255),  # bicycle - 黄
    2: (0, 165, 255),  # car - 橙
    3: (255, 0, 255),  # motorcycle - 品红
    5: (255, 0, 0),    # bus - 蓝
    6: (0, 255, 0),    # train - 绿
    7: (128, 0, 128),  # truck - 紫
}


class YOLO26LiDARFilter:
    def __init__(self):
        rospy.init_node('yolo26_lidar_filter', log_level=rospy.INFO)

        # ---- 参数 ----
        self.model_path = rospy.get_param('~model_path',
                                          '/home/rain/yolo26n-seg.pt')
        self.conf_threshold = rospy.get_param('~conf_threshold', 0.5)
        self.time_tolerance = rospy.get_param('~time_tolerance', 0.15)
        self.inference_every_n = rospy.get_param('~inference_every_n', 2)
        self.device = rospy.get_param('~device', 'cuda:0')
        self.imgsz = rospy.get_param('~imgsz', 640)
        self.publish_vis = rospy.get_param('~publish_vis', True)
        self.image_topic = rospy.get_param('~image_topic', '/csi_camera/image_raw')
        self.lidar_topic = rospy.get_param('~lidar_topic', '/livox/lidar')
        self.filtered_lidar_topic = rospy.get_param('~filtered_lidar_topic',
                                                    '/livox/lidar_filtered')
        self.mask_topic = rospy.get_param('~mask_topic', '/yolo26/masks')
        self.vis_topic = rospy.get_param('~vis_topic', '/yolo26/visualization')
        self.detections_topic = rospy.get_param('~detections_topic',
                                                '/yolo26/detections')

        self.device = self._resolve_device(self.device)

        # ---- 相机矩阵和畸变矫正 ----
        self.K = np.array([[FX, 0, CX],
                           [0, FY, CY],
                           [0, 0, 1]], dtype=np.float32)
        self.D = np.array([K1, K2, P1, P2], dtype=np.float32)
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            self.K, self.D, None, self.K,
            (IMAGE_W, IMAGE_H), cv2.CV_32FC1)

        # ---- 加载 YOLO 模型 ----
        rospy.loginfo(f"Loading YOLO26-seg: {self.model_path}")
        t0 = time.time()
        self.model = YOLO(self.model_path, task='segment')
        self.model.to(self.device)

        # Warmup: 防止首次推理阻塞 callback
        rospy.loginfo("Warmup inference...")
        dummy = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        _ = self.model(dummy, verbose=False, conf=self.conf_threshold,
                       device=self.device, imgsz=self.imgsz, half=False)
        rospy.loginfo(f"Model ready ({time.time() - t0:.1f}s)")

        # ---- 状态 ----
        self.bridge = CvBridge()
        self.latest_mask = None          # (timestamp_sec, mask_img_undist, classes)
        self.mask_lock = threading.Lock()
        self.frame_count = 0
        self.infer_count = 0
        self.filter_count = 0
        self.total_removed = 0
        self.last_status_log = time.time()

        # ---- 推理线程 ----
        self.image_queue = deque(maxlen=1)
        self.infer_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.infer_thread.start()

        # ---- Subscribers ----
        self.image_sub = rospy.Subscriber(
            self.image_topic, Image,
            self.image_callback, queue_size=2,
            buff_size=30 * 1024 * 1024)
        self.lidar_sub = rospy.Subscriber(
            self.lidar_topic, CustomMsg,
            self.lidar_callback, queue_size=10)

        # ---- Publishers ----
        self.lidar_pub = rospy.Publisher(
            self.filtered_lidar_topic, CustomMsg, queue_size=10)
        self.mask_pub = rospy.Publisher(
            self.mask_topic, Image, queue_size=2)
        self.vis_pub = rospy.Publisher(
            self.vis_topic, Image, queue_size=2)
        self.detections_pub = rospy.Publisher(
            self.detections_topic, String, queue_size=10)

        rospy.loginfo("YOLO26 LiDAR Filter ready | "
                      f"dynamic_classes={list(DYNAMIC_CLASSES.values())} | "
                      f"device={self.device} | "
                      f"image={self.image_topic} | lidar={self.lidar_topic}")

    def _resolve_device(self, requested_device):
        if requested_device == 'auto':
            return 'cuda:0' if torch.cuda.is_available() else 'cpu'

        if requested_device.startswith('cuda') and not torch.cuda.is_available():
            rospy.logwarn(f"Requested device {requested_device}, but CUDA is not "
                          "available. Falling back to CPU.")
            return 'cpu'

        return requested_device

    def _publish_lidar(self, msg):
        if rospy.is_shutdown():
            return
        try:
            self.lidar_pub.publish(msg)
        except rospy.ROSException as exc:
            if not rospy.is_shutdown():
                rospy.logwarn(f"LiDAR publish skipped: {exc}")

    def _publish_visualization(self, stamp, image_bgr):
        if not self.publish_vis or rospy.is_shutdown():
            return
        try:
            vis_msg = self.bridge.cv2_to_imgmsg(image_bgr, encoding='bgr8')
            vis_msg.header.stamp = stamp
            vis_msg.header.frame_id = 'csi_camera'
            self.vis_pub.publish(vis_msg)
        except rospy.ROSException as exc:
            if not rospy.is_shutdown():
                rospy.logwarn(f"Visualization publish skipped: {exc}")

    # ================================================================
    # 推理线程
    # ================================================================
    def _inference_loop(self):
        """独立线程: 从队列取图像 → YOLO 推理 → 更新 latest_mask"""
        while not rospy.is_shutdown():
            try:
                if not self.image_queue:
                    rospy.sleep(0.005)
                    continue

                img_stamp, img_bgr = self.image_queue.pop()
                self.image_queue.clear()  # 只处理最新帧

                # 畸变矫正
                img_undist = cv2.remap(img_bgr, self.map_x, self.map_y,
                                       cv2.INTER_LINEAR)

                # YOLO 推理
                t_infer = time.time()
                results = self.model(img_undist, verbose=False,
                                     conf=self.conf_threshold,
                                     device=self.device, imgsz=self.imgsz,
                                     half=False)
                dt = (time.time() - t_infer) * 1000
                self.infer_count += 1

                # 提取 mask
                mask_img = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
                detected_classes = []

                if (results[0].masks is not None and
                        results[0].boxes is not None):
                    masks = results[0].masks.data.cpu().numpy()    # (N, H_m, W_m)
                    classes = results[0].boxes.cls.cpu().numpy()   # (N,)
                    confs = results[0].boxes.conf.cpu().numpy()

                    for i, cls_id in enumerate(classes):
                        cid = int(cls_id)
                        if cid in DYNAMIC_CLASSES:
                            # 将 mask resize 到原始图像尺寸
                            m = masks[i]
                            m_resized = cv2.resize(m, (IMAGE_W, IMAGE_H),
                                                   interpolation=cv2.INTER_LINEAR)
                            mask_img[m_resized > 0.5] = cid + 1  # +1 避免 0=背景冲突
                            detected_classes.append({
                                'class_id': cid,
                                'class_name': DYNAMIC_CLASSES[cid],
                                'confidence': float(confs[i]),
                            })

                # 更新最新 mask
                with self.mask_lock:
                    self.latest_mask = (img_stamp, mask_img, detected_classes)

                # 发布 mask
                mask_msg = self.bridge.cv2_to_imgmsg(mask_img, encoding='mono8')
                mask_msg.header.stamp = img_stamp
                mask_msg.header.frame_id = 'csi_camera'
                self.mask_pub.publish(mask_msg)

                detection_msg = String()
                detection_msg.data = json.dumps({
                    'stamp': img_stamp.to_sec(),
                    'num_dynamic_instances': len(detected_classes),
                    'dynamic_instances': detected_classes,
                    'inference_ms': dt,
                }, ensure_ascii=True)
                self.detections_pub.publish(detection_msg)

                # 每次推理都发布一张可视化，方便 RViz/rqt_image_view 立刻看到画面。
                if self.publish_vis:
                    vis = self._draw_visualization(img_undist, results[0], dt)
                    self._publish_visualization(img_stamp, vis)

                if detected_classes:
                    names = [d['class_name'] for d in detected_classes]
                    rospy.logdebug(f"Infer #{self.infer_count}: {dt:.1f}ms | "
                                   f"detected: {names}")

            except Exception as e:
                rospy.logerr(f"Inference error: {e}")
                import traceback
                traceback.print_exc()

    # ================================================================
    # 图像回调: 丢入推理队列
    # ================================================================
    def image_callback(self, msg):
        self.frame_count += 1
        # 跳帧: 只推理每第 N 帧
        if self.frame_count % self.inference_every_n != 0:
            return

        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._publish_visualization(msg.header.stamp, img)
            self.image_queue.append((msg.header.stamp, img))
        except Exception as e:
            rospy.logerr(f"Image decode error: {e}")

    # ================================================================
    # LiDAR 回调: 投影 → 过滤 → 发布
    # ================================================================
    def lidar_callback(self, msg):
        with self.mask_lock:
            current_mask = self.latest_mask

        # 没有 mask 或 没有检测到动态目标 → 直接透传
        if current_mask is None or not current_mask[2]:
            self._publish_lidar(msg)
            return

        mask_time, mask_img, detected_classes = current_mask

        # 时间同步检查
        lidar_time = msg.header.stamp.to_sec()
        if abs(lidar_time - mask_time.to_sec()) > self.time_tolerance:
            self._publish_lidar(msg)
            return

        num_points = msg.point_num
        if num_points == 0:
            self._publish_lidar(msg)
            return

        # ---- 点云 → numpy (向量化) ----
        pts = np.empty((num_points, 3), dtype=np.float32)
        pts[:, 0] = [p.x for p in msg.points]
        pts[:, 1] = [p.y for p in msg.points]
        pts[:, 2] = [p.z for p in msg.points]

        # ---- 变换到相机坐标系 ----
        ones = np.ones((num_points, 1), dtype=np.float32)
        pts_cam = np.hstack([pts, ones]) @ T_CL.T

        # ---- 投影到图像平面 ----
        z_cam = pts_cam[:, 2]
        in_front = z_cam > 0.1

        u = np.full(num_points, -1, dtype=np.int32)
        v = np.full(num_points, -1, dtype=np.int32)

        if in_front.any():
            idx = np.where(in_front)[0]
            u[idx] = np.round(FX * pts_cam[idx, 0] / z_cam[idx] + CX).astype(np.int32)
            v[idx] = np.round(FY * pts_cam[idx, 1] / z_cam[idx] + CY).astype(np.int32)

        in_image = (u >= 0) & (u < IMAGE_W) & (v >= 0) & (v < IMAGE_H)
        valid = in_front & in_image

        # ---- 查 mask 表: 动态点标记 ----
        is_dynamic = np.zeros(num_points, dtype=bool)
        if valid.any() and np.any(mask_img):
            idx_valid = np.where(valid)[0]
            pixel_vals = mask_img[v[idx_valid], u[idx_valid]]
            is_dynamic[idx_valid] = pixel_vals > 0

        removed = int(is_dynamic.sum())
        if removed == 0:
            self._publish_lidar(msg)  # 无动态点，直接透传
            return

        keep = ~is_dynamic

        # ---- 构建过滤后的 CustomMsg ----
        filtered = CustomMsg()
        filtered.header = msg.header
        filtered.timebase = msg.timebase
        filtered.lidar_id = msg.lidar_id
        # rsvd 兼容 list 和 bytes
        rsvd_val = msg.rsvd
        if isinstance(rsvd_val, (list, tuple)):
            filtered.rsvd = bytes(rsvd_val)
        else:
            filtered.rsvd = rsvd_val
        filtered.point_num = int(keep.sum())

        keep_indices = np.where(keep)[0]
        for i in keep_indices:
            src = msg.points[i]
            pt = CustomPoint()
            pt.offset_time = src.offset_time
            pt.x = src.x
            pt.y = src.y
            pt.z = src.z
            pt.reflectivity = src.reflectivity
            pt.tag = src.tag
            pt.line = src.line
            filtered.points.append(pt)

        self.filter_count += 1
        self.total_removed += removed

        rospy.loginfo_throttle(2, (
            f"Filter #{self.filter_count}: "
            f"removed {removed}/{num_points} dynamic pts "
            f"(total: {self.total_removed}) | "
            f"classes: {[d['class_name'] for d in detected_classes]}"))

        self._publish_lidar(filtered)

    # ================================================================
    # 可视化
    # ================================================================
    def _draw_visualization(self, img, result, dt_ms):
        vis = img.copy()
        overlay = vis.copy()

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, cls_id in zip(boxes, classes):
                cid = int(cls_id)
                is_dynamic = cid in DYNAMIC_CLASSES
                color = CLASS_COLORS.get(cid, (128, 128, 128))

                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                label = f"{'DYN' if is_dynamic else 'STA'} {cid}"
                cv2.putText(vis, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # 绘制 mask 半透明叠加
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for i, cls_id in enumerate(classes):
                if int(cls_id) in DYNAMIC_CLASSES:
                    m = cv2.resize(masks[i], (IMAGE_W, IMAGE_H),
                                   interpolation=cv2.INTER_LINEAR)
                    color = CLASS_COLORS.get(int(cls_id), (0, 0, 255))
                    overlay[m > 0.5] = color
            vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)

        # 左上角延迟
        if self.device.startswith('cuda') and torch.cuda.is_available():
            mem_text = f"GPU:{torch.cuda.memory_allocated(0)/1024**2:.0f}MB"
        else:
            mem_text = "CPU"

        cv2.putText(vis, f"YOLO26-seg | {dt_ms:.1f}ms | {mem_text}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return vis

    def run(self):
        rospy.spin()


# ================================================================
if __name__ == '__main__':
    node = YOLO26LiDARFilter()
    node.run()
