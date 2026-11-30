import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import os

class VirtualCameraNode(Node):
    def __init__(self):
        super().__init__('virtual_camera_node')
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
        self.bridge = CvBridge()

        img_path = os.path.expanduser('~/ros2_ws/celda_test.png')
        if os.path.exists(img_path):
            self.frame = cv2.imread(img_path)
            self.get_logger().info(f'Cargando imagen personalizada: {img_path}')
        else:
            self.frame = np.full((480, 640, 3), 200, dtype=np.uint8)
            cv2.rectangle(self.frame, (100, 180), (180, 260), (0, 0, 255), -1)  # Rojo
            cv2.rectangle(self.frame, (280, 180), (360, 260), (0, 255, 0), -1)  # Verde
            cv2.rectangle(self.frame, (460, 180), (540, 260), (255, 0, 0), -1)  # Azul
            self.get_logger().info('Publicando imagen sintética y camera_info (640x480).')

        self.timer = self.create_timer(0.1, self.timer_callback)

    def timer_callback(self):
        now = self.get_clock().now().to_msg()

        # 1. Publicar imagen
        img_msg = self.bridge.cv2_to_imgmsg(self.frame, encoding='bgr8')
        img_msg.header.stamp = now
        img_msg.header.frame_id = 'camera_link'
        self.image_pub.publish(img_msg)

        # 2. Publicar CameraInfo (modelo pinhole calibrado)
        info_msg = CameraInfo()
        info_msg.header.stamp = now
        info_msg.header.frame_id = 'camera_link'
        info_msg.height = 480
        info_msg.width = 640
        info_msg.distortion_model = 'plumb_bob'
        info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        # fx=525, fy=525, cx=320, cy=240
        info_msg.k = [525.0, 0.0, 320.0,
                      0.0, 525.0, 240.0,
                      0.0,   0.0,   1.0]
        info_msg.r = [1.0, 0.0, 0.0,
                      0.0, 1.0, 0.0,
                      0.0, 0.0, 1.0]
        info_msg.p = [525.0, 0.0, 320.0, 0.0,
                      0.0, 525.0, 240.0, 0.0,
                      0.0,   0.0,   1.0, 0.0]
        self.info_pub.publish(info_msg)

def main(args=None):
    rclpy.init(args=args)
    node = VirtualCameraNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
