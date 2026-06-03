#!/usr/bin/env python3
"""Livox CustomMsg → sensor_msgs/PointCloud2 转换"""
import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from livox_ros_driver2.msg import CustomMsg
import struct

def custommsg_to_pointcloud2(msg):
    """CustomMsg → PointCloud2 (xyz + intensity + line)"""
    n = msg.point_num
    cloud = PointCloud2()
    cloud.header = msg.header
    cloud.height = 1
    cloud.width = n
    cloud.fields = [
        PointField('x', 0, PointField.FLOAT32, 1),
        PointField('y', 4, PointField.FLOAT32, 1),
        PointField('z', 8, PointField.FLOAT32, 1),
        PointField('intensity', 12, PointField.FLOAT32, 1),
        PointField('line', 16, PointField.UINT8, 1),
    ]
    cloud.point_step = 20  # 3*float32 + float32 + uint8 = 17 + 3 padding
    cloud.row_step = cloud.point_step * n
    cloud.is_bigendian = False
    cloud.is_dense = True
    cloud.data = b''
    for pt in msg.points:
        cloud.data += struct.pack('<ffffBxxx', pt.x, pt.y, pt.z,
                                  float(pt.reflectivity), pt.line)
    return cloud

class LivoxToPointCloud2:
    def __init__(self):
        rospy.init_node('livox_to_pointcloud2', anonymous=True)
        self.topic_in = rospy.get_param('~topic_in', '/livox/lidar_filtered')
        self.topic_out = rospy.get_param('~topic_out', '/livox/lidar_filtered_pc2')
        self.sub = rospy.Subscriber(self.topic_in, CustomMsg, self.callback, queue_size=10)
        self.pub = rospy.Publisher(self.topic_out, PointCloud2, queue_size=10)
        rospy.loginfo(f"Converting {self.topic_in} → {self.topic_out}")

    def callback(self, msg):
        if rospy.is_shutdown():
            return
        try:
            self.pub.publish(custommsg_to_pointcloud2(msg))
        except rospy.ROSException as exc:
            if not rospy.is_shutdown():
                rospy.logwarn(f"PointCloud2 publish skipped: {exc}")

    def run(self):
        rospy.spin()

if __name__ == '__main__':
    LivoxToPointCloud2().run()
