import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster
from cv_bridge import CvBridge
from sklearn.neural_network import MLPClassifier


class AIColorDetectorNode(Node):
    def __init__(self):
        super().__init__('ai_color_detector_node')
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.info_sub = self.create_subscription(
            CameraInfo, '/camera/camera_info', self.info_callback, 10)

        self.annotated_pub = self.create_publisher(Image, '/camera/image_annotated', 10)
        self.detection_pub = self.create_publisher(String, '/detected_objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/detected_markers', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.bridge = CvBridge()

        self.fx, self.fy = 525.0, 525.0
        self.cx_cam, self.cy_cam = 320.0, 240.0
        self.cam_height = 0.42
        self.table_center_x = 0.25

        self.classes = ['Rojo', 'Verde', 'Azul']
        self.base_bgr = {
            'Rojo': np.array([0, 0, 255], dtype=np.float32),
            'Verde': np.array([0, 255, 0], dtype=np.float32),
            'Azul': np.array([255, 0, 0], dtype=np.float32),
        }
        self.box_colors = {'Rojo': (0, 0, 255), 'Verde': (0, 200, 0), 'Azul': (255, 0, 0)}
        self.rgba_colors = {
            'Rojo': (1.0, 0.0, 0.0, 0.9),
            'Verde': (0.0, 1.0, 0.0, 0.9),
            'Azul': (0.0, 0.0, 1.0, 0.9),
        }

        self.model = self.train_synthetic_model()
        self.run_benchmark()
        self.get_logger().info('Nodo detector con IA (MLP) + TF2 + Marcadores iniciado.')

    def extract_features(self, roi_bgr):
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mean_bgr = roi_bgr.mean(axis=(0, 1)) / 255.0
        std_bgr = roi_bgr.std(axis=(0, 1)) / 255.0
        mean_hsv = hsv.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0])
        return np.concatenate([mean_bgr, std_bgr, mean_hsv])

    def generate_patch(self, color_name, severe=False):
        rng = np.random.default_rng()
        base = self.base_bgr[color_name]
        # Variar iluminación (escala de brillo), tinta ambiental y ruido gaussiano
        gain = rng.uniform(0.20, 1.15) if severe else rng.uniform(0.35, 1.15)
        ambient = rng.uniform(-30, 50, size=3) if severe else rng.uniform(-15, 25, size=3)
        noise_std = 25.0 if severe else 12.0

        patch = np.tile(base, (32, 32, 1)) * gain + ambient
        patch += rng.normal(0, noise_std, patch.shape)
        return np.clip(patch, 0, 255).astype(np.uint8)

    def train_synthetic_model(self):
        X, y = [], []
        for idx, name in enumerate(self.classes):
            for _ in range(200):
                patch = self.generate_patch(name, severe=True)
                X.append(self.extract_features(patch))
                y.append(idx)
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42)
        clf.fit(np.array(X), np.array(y))
        return clf

    def classify_hsv_baseline(self, roi_bgr):
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        ranges = {
            'Rojo': [(np.array([0, 120, 70]), np.array([10, 255, 255])),
                     (np.array([170, 120, 70]), np.array([180, 255, 255]))],
            'Verde': [(np.array([40, 100, 70]), np.array([80, 255, 255]))],
            'Azul': [(np.array([100, 150, 70]), np.array([140, 255, 255]))],
        }
        best_color, best_pixels = 'Desconocido', 0
        for name, r_list in ranges.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in r_list:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
            count = int(np.count_nonzero(mask))
            if count > best_pixels:
                best_pixels, best_color = count, name
        return best_color if best_pixels > 50 else 'Desconocido'

    def run_benchmark(self):
        # Evaluar 150 muestras sintéticas con cambios fuertes de iluminación y ruido
        test_patches, labels = [], []
        for name in self.classes:
            for _ in range(50):
                test_patches.append(self.generate_patch(name, severe=True))
                labels.append(name)

        t0 = time.perf_counter()
        hsv_ok = sum(self.classify_hsv_baseline(p) == lbl for p, lbl in zip(test_patches, labels))
        hsv_ms = (time.perf_counter() - t0) * 1000.0 / len(test_patches)

        t1 = time.perf_counter()
        ai_ok = 0
        for p, lbl in zip(test_patches, labels):
            pred = self.classes[self.model.predict([self.extract_features(p)])[0]]
            if pred == lbl:
                ai_ok += 1
        ai_ms = (time.perf_counter() - t1) * 1000.0 / len(test_patches)

        self.get_logger().info(
            f'\n=== COMPARACION RF6 (150 pruebas con variacion de luz/ruido) ===\n'
            f'Clasico (HSV): Exactitud = {hsv_ok/1.5:.1f}% | Tiempo = {hsv_ms:.3f} ms/obj | Fallas = {150-hsv_ok}\n'
            f'IA (MLP):      Exactitud = {ai_ok/1.5:.1f}% | Tiempo = {ai_ms:.3f} ms/obj | Fallas = {150-ai_ok}\n'
            f'================================================================'
        )

    def info_callback(self, msg):
        self.fx, self.cx_cam = msg.k[0], msg.k[2]
        self.fy, self.cy_cam = msg.k[4], msg.k[5]

    def pixel_to_world(self, u, v):
        x_world = self.table_center_x - ((v - self.cy_cam) * self.cam_height / self.fy)
        y_world = -((u - self.cx_cam) * self.cam_height / self.fx)
        return x_world, y_world, 0.025

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Segmentar cualquier objeto con saturación respecto a la mesa gris
        obj_mask = cv2.inRange(hsv[:, :, 1], 40, 255)
        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        annotated = frame.copy()
        detections = []
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        marker_id = 0

        for cnt in contours:
            if cv2.contourArea(cnt) > 500:
                x, y, w, h = cv2.boundingRect(cnt)
                roi = frame[y:y + h, x:x + w]
                feats = self.extract_features(roi)
                probs = self.model.predict_proba([feats])[0]
                pred_idx = int(np.argmax(probs))
                color_name = self.classes[pred_idx]
                conf = probs[pred_idx] * 100.0

                cx, cy = x + w // 2, y + h // 2
                wx, wy, wz = self.pixel_to_world(cx, cy)
                detections.append(f'{color_name}:({wx:.3f},{wy:.3f},{wz:.3f})')

                bgr = self.box_colors[color_name]
                cv2.rectangle(annotated, (x, y), (x + w, y + h), bgr, 2)
                cv2.circle(annotated, (cx, cy), 4, (0, 0, 0), -1)
                cv2.putText(annotated, f'IA:{color_name} {conf:.0f}%', (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2)

                t = TransformStamped()
                t.header.stamp = now
                t.header.frame_id = 'world'
                t.child_frame_id = f'objeto_{color_name.lower()}'
                t.transform.translation.x = wx
                t.transform.translation.y = wy
                t.transform.translation.z = wz
                t.transform.rotation.w = 1.0
                self.tf_broadcaster.sendTransform(t)

                m = Marker()
                m.header.stamp = now
                m.header.frame_id = 'world'
                m.ns = 'objetos_detectados_ia'
                m.id = marker_id
                marker_id += 1
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = wx, wy, wz
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.05
                m.color.r, m.color.g, m.color.b, m.color.a = self.rgba_colors[color_name]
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
    node = AIColorDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
