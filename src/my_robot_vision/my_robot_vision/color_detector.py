import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster
from cv_bridge import CvBridge
import cv2
import numpy as np

class ColorDetectorNode(Node):
    def __init__(self):
        super().__init__('color_detector_node')
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.info_sub = self.create_subscription(
            CameraInfo, '/camera/camera_info', self.info_callback, 10)

        self.annotated_pub = self.create_publisher(Image, '/camera/image_annotated', 10)
        self.detection_pub = self.create_publisher(String, '/detected_objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/detected_markers', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.bridge = CvBridge()

        # Parámetros intrínsecos por defecto (se actualizan al recibir camera_info)
        self.fx = 525.0
        self.fy = 525.0
        self.cx_cam = 320.0
        self.cy_cam = 240.0
        # Altura de la cámara sobre la mesa (m) y desplazamiento del centro de la mesa en X (m)
        self.cam_height = 0.42
        self.table_center_x = 0.25

        self.color_ranges = {
            'Rojo': [
                (np.array([0, 120, 70]), np.array([10, 255, 255])),
                (np.array([170, 120, 70]), np.array([180, 255, 255]))
            ],
            'Verde': [
                (np.array([40, 100, 70]), np.array([80, 255, 255]))
            ],
            'Azul': [
                (np.array([100, 150, 70]), np.array([140, 255, 255]))
            ]
        }

        self.box_colors = {
            'Rojo': (0, 0, 255),
            'Verde': (0, 200, 0),
            'Azul': (255, 0, 0)
        }
        self.rgba_colors = {
            'Rojo': (1.0, 0.0, 0.0, 0.9),
            'Verde': (0.0, 1.0, 0.0, 0.9),
            'Azul': (0.0, 0.0, 1.0, 0.9)
        }
        self.get_logger().info('Detector HSV + TF2 + Marcadores RViz2 iniciado.')

    def info_callback(self, msg):
        self.fx = msg.k[0]
        self.cx_cam = msg.k[2]
        self.fy = msg.k[4]
        self.cy_cam = msg.k[5]

    def pixel_to_world(self, u, v):
        # Proyección inversa pinhole asumiendo cámara cenital (eye-to-hand)
        x_world = self.table_center_x - ((v - self.cy_cam) * self.cam_height / self.fy)
        y_world = -((u - self.cx_cam) * self.cam_height / self.fx)
        z_world = 0.025  # Centro de un cubo de 5 cm sobre la mesa (Z=0)
        return x_world, y_world, z_world

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        annotated = frame.copy()
        detections = []
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        marker_id = 0

        for color_name, ranges in self.color_ranges.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                if cv2.contourArea(cnt) > 500:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cx, cy = x + w // 2, y + h // 2
                    wx, wy, wz = self.pixel_to_world(cx, cy)

                    detections.append(f'{color_name}:({wx:.3f},{wy:.3f},{wz:.3f})')

                    # 1. Dibujar en imagen anotada
                    bgr = self.box_colors[color_name]
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), bgr, 2)
                    cv2.circle(annotated, (cx, cy), 4, (0, 0, 0), -1)
                    cv2.putText(annotated, f'{color_name} ({wx:.2f},{wy:.2f}m)', (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2)

                    # 2. Publicar transformación TF2 (world -> objeto_<color>)
                    t = TransformStamped()
                    t.header.stamp = now
                    t.header.frame_id = 'world'
                    t.child_frame_id = f'objeto_{color_name.lower()}'
                    t.transform.translation.x = wx
                    t.transform.translation.y = wy
                    t.transform.translation.z = wz
                    t.transform.rotation.w = 1.0
                    self.tf_broadcaster.sendTransform(t)

                    # 3. Crear marcador 3D para RViz2
                    m = Marker()
                    m.header.stamp = now
                    m.header.frame_id = 'world'
                    m.ns = 'objetos_detectados'
                    m.id = marker_id
                    marker_id += 1
                    m.type = Marker.CUBE
                    m.action = Marker.ADD
                    m.pose.position.x = wx
                    m.pose.position.y = wy
                    m.pose.position.z = wz
                    m.pose.orientation.w = 1.0
                    m.scale.x = 0.05
                    m.scale.y = 0.05
                    m.scale.z = 0.05
                    r, g, b, a = self.rgba_colors[color_name]
                    m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a
                    marker_array.markers.append(m)

        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out_msg.header = msg.header
        self.annotated_pub.publish(out_msg)

        det_msg = String()
        det_msg.data = ', '.join(detections) if detections else 'Ninguno'
        self.detection_pub.publish(det_msg)

        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = ColorDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
