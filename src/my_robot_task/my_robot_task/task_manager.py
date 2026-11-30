import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener, TransformException


class TaskManagerFSM(Node):
    def __init__(self):
        super().__init__('task_manager_fsm')

        # Suscripción a percepciones y receptor TF2
        self.sub = self.create_subscription(String, '/detected_objects', self.vision_callback, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publicadores: estados articulares y marcador de texto de la FSM en RViz2
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.state_marker_pub = self.create_publisher(Marker, '/fsm_state_marker', 10)

        self.joint_names = [
            'joint_1_waist',
            'joint_2_shoulder',
            'joint_3_elbow',
            'joint_4_wrist',
        ]

        # Parámetros geométricos del manipulador 4 GDL (en metros) para IK analítica
        self.z_base = 0.15
        self.l1 = 0.24
        self.l2 = 0.22
        self.l3 = 0.06  # Offset vertical del efector final (agarre desde arriba)

        # Zonas de depósito (X, Y, Z) en metros por clase
        self.drop_zones = {
            'rojo':  (0.15,  0.28, 0.08),
            'verde': (0.00,  0.30, 0.08),
            'azul':  (0.15, -0.28, 0.08),
        }

        self.home_joints = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        self.current_joints = self.home_joints.copy()
        self.target_joints = self.home_joints.copy()

        # Estado de la FSM (9 estados oficiales)
        self.state = 'HOME'
        self.detected_colors = []
        self.processed_colors = set()
        self.current_color = None
        self.target_xyz = None
        self.retries = 0
        self.max_retries = 3
        self.wait_ticks = 0

        # Métricas para el estado FIN
        self.start_time = time.time()
        self.obj_start_time = None
        self.obj_times = []
        self.success_count = 0
        self.recovery_count = 0
        self.metrics_printed = False

        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz
        self.get_logger().info('[FSM] Iniciada en estado: HOME')

    def vision_callback(self, msg):
        if msg.data == 'Ninguno':
            return
        found = []
        for color in ['Rojo', 'Verde', 'Azul']:
            if color in msg.data:
                found.append(color.lower())
        self.detected_colors = found

    def solve_ik_4dof(self, x, y, z):
        """Cinemática inversa analítica de posición (4 GDL, agarre vertical)."""
        q1 = math.atan2(y, x)
        r = math.hypot(x, y)
        z_w = (z + self.l3) - self.z_base
        d = math.hypot(r, z_w)

        # Verificar espacio de trabajo
        if d > (self.l1 + self.l2) * 0.99 or d < abs(self.l1 - self.l2):
            return None

        cos_q3 = (d**2 - self.l1**2 - self.l2**2) / (2.0 * self.l1 * self.l2)
        cos_q3 = max(-1.0, min(1.0, cos_q3))
        q3 = -math.acos(cos_q3)  # Configuración codo arriba

        alpha = math.atan2(z_w, r)
        cos_beta = (self.l1**2 + d**2 - self.l2**2) / (2.0 * self.l1 * d)
        cos_beta = max(-1.0, min(1.0, cos_beta))
        beta = math.acos(cos_beta)

        q2 = (math.pi / 2.0) - (alpha + beta)
        q4 = max(-1.57, min(1.57, -(q2 + q3)))
        return np.array([q1, q2, q3, q4], dtype=float)

    def lookup_object_pose(self, color):
        frame = f'objeto_{color}'
        try:
            tf = self.tf_buffer.lookup_transform('world', frame, rclpy.time.Time())
            t = tf.transform.translation
            return (t.x, t.y, t.z)
        except TransformException:
            return None

    def publish_state_marker(self):
        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'world'
        m.ns = 'fsm_status'
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 0.55
        m.pose.orientation.w = 1.0
        m.scale.z = 0.07
        m.color.r = 1.0 if self.state == 'RECUPERACIÓN' else 0.1
        m.color.g = 1.0 if self.state in ('FIN', 'TOMAR', 'SOLTAR') else 0.9
        m.color.b = 0.2 if self.state == 'RECUPERACIÓN' else 1.0
        m.color.a = 1.0
        obj_txt = f' ({self.current_color.upper()})' if self.current_color else ''
        m.text = f'FSM: {self.state}{obj_txt}'
        self.state_marker_pub.publish(m)

    def set_state(self, new_state):
        if self.state != new_state:
            self.state = new_state
            self.get_logger().info(f'[FSM] -> {self.state}')

    def trigger_recovery(self, reason):
        self.recovery_count += 1
        self.get_logger().warn(f'[FSM] Falla detectada: {reason}. Entrando a RECUPERACIÓN.')
        self.set_state('RECUPERACIÓN')

    def control_loop(self):
        # 1. Interpolación suave de articulaciones
        diff = self.target_joints - self.current_joints
        if np.linalg.norm(diff) > 0.02:
            self.current_joints += diff * 0.12
        elif self.wait_ticks > 0:
            self.wait_ticks -= 1
        else:
            self.step_fsm()

        # 2. Publicar /joint_states y marcador de texto de la FSM
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.joint_names
        js.position = self.current_joints.tolist()
        self.joint_pub.publish(js)
        self.publish_state_marker()

    def step_fsm(self):
        if self.state == 'HOME':
            self.target_joints = self.home_joints.copy()
            self.wait_ticks = 10
            self.set_state('DETECTAR')

        elif self.state == 'DETECTAR':
            pending = [c for c in self.detected_colors if c not in self.processed_colors]
            if not pending:
                if self.processed_colors:
                    self.set_state('FIN')
                return
            self.current_color = pending[0]
            pose = self.lookup_object_pose(self.current_color)
            if pose is None:
                self.trigger_recovery(f'No se encontró TF2 para objeto_{self.current_color}')
                return
            self.target_xyz = pose
            self.obj_start_time = time.time()
            # Aproximación segura 10 cm arriba del objeto
            q_approach = self.solve_ik_4dof(pose[0], pose[1], pose[2] + 0.10)
            if q_approach is None:
                self.trigger_recovery(f'Pose fuera de alcance para {self.current_color}')
                return
            self.target_joints = q_approach
            self.set_state('APROXIMAR')

        elif self.state == 'APROXIMAR':
            x, y, z = self.target_xyz
            q_pick = self.solve_ik_4dof(x, y, z)
            if q_pick is None:
                self.trigger_recovery('Falla de IK al descender en TOMAR')
                return
            self.target_joints = q_pick
            self.wait_ticks = 10  # Simula cierre de pinza
            self.set_state('TOMAR')

        elif self.state == 'TOMAR':
            dx, dy, dz = self.drop_zones[self.current_color]
            q_drop = self.solve_ik_4dof(dx, dy, dz + 0.08)
            if q_drop is None:
                self.trigger_recovery('Zona de depósito fuera de alcance')
                return
            self.target_joints = q_drop
            self.set_state('TRANSPORTAR')

        elif self.state == 'TRANSPORTAR':
            dx, dy, dz = self.drop_zones[self.current_color]
            q_release = self.solve_ik_4dof(dx, dy, dz)
            self.target_joints = q_release if q_release is not None else self.home_joints.copy()
            self.wait_ticks = 10  # Simula apertura de pinza
            self.set_state('SOLTAR')

        elif self.state == 'SOLTAR':
            self.target_joints = self.home_joints.copy()
            self.set_state('VERIFICAR')

        elif self.state == 'VERIFICAR':
            self.processed_colors.add(self.current_color)
            self.success_count += 1
            if self.obj_start_time is not None:
                self.obj_times.append(time.time() - self.obj_start_time)
            self.current_color = None
            self.retries = 0
            pending = [c for c in self.detected_colors if c not in self.processed_colors]
            if pending:
                self.set_state('DETECTAR')
            else:
                self.set_state('FIN')

        elif self.state == 'RECUPERACIÓN':
            self.target_joints = self.home_joints.copy()
            self.retries += 1
            if self.retries <= self.max_retries:
                self.get_logger().info(f'[FSM] Reintento {self.retries}/{self.max_retries}, volviendo a HOME.')
                self.wait_ticks = 15
                self.set_state('HOME')
            else:
                self.get_logger().error('[FSM] Máximo de reintentos alcanzado. Abortando a FIN.')
                self.set_state('FIN')

        elif self.state == 'FIN':
            if not self.metrics_printed:
                total_t = time.time() - self.start_time
                avg_t = sum(self.obj_times) / len(self.obj_times) if self.obj_times else 0.0
                self.get_logger().info(
                    f'\n=== METRICAS FINALES DE LA CORRIDA (RF5) ===\n'
                    f'Objetos clasificados: {self.success_count}/3\n'
                    f'Tasa de exito:        {(self.success_count / 3.0) * 100.0:.1f}%\n'
                    f'Tiempo promedio/obj:  {avg_t:.2f} s\n'
                    f'Tiempo total corrida: {total_t:.2f} s\n'
                    f'Eventos RECUPERACION: {self.recovery_count}\n'
                    f'============================================'
                )
                self.metrics_printed = True


def main(args=None):
    rclpy.init(args=args)
    node = TaskManagerFSM()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
