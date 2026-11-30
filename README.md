# Celda Robótica Autónoma de Clasificación (4 GDL) — ROS 2

**Universidad de Guadalajara**  
**Carrera:** Ingeniería en Mecatrónica Inteligente  
**Materia:** Programación Robótica

Sistema autónomo en simulación basado en **ROS 2 Jazzy** que integra percepción por visión artificial (método clásico HSV y componente de Inteligencia Artificial con red neuronal MLP), estimación de pose en **TF2**, cinemática inversa analítica para un manipulador de **4 grados de libertad (GDL)** y coordinación mediante una **Máquina de Estados Finitos (FSM)** de 9 estados con manejo de fallas y métricas de desempeño.

---

## 1. Arquitectura y estructura de paquetes

El espacio de trabajo (`ros2_ws/src/`) está organizado de forma modular:

```text
ros2_ws/src/
├── my_robot_description/   # Modelo URDF/Xacro del brazo 4 GDL (joint_1_waist a joint_4_wrist) y cámara
├── my_robot_vision/        # Cámara virtual (imagen + camera_info), detector HSV y detector con IA (MLP)
├── my_robot_task/          # Gestor de tarea: FSM de 9 estados, IK analítica 4 GDL y marcadores RViz2
└── my_robot_bringup/       # Archivo de lanzamiento unificado (bringup.launch.py)
```

### Flujo de información

1. **`virtual_camera`** publica la vista cenital ($640 \times 480$) en `/camera/image_raw` y la calibración intrínseca en `/camera/camera_info`.
2. **`ai_color_detector`** (o `color_detector` en modo clásico) clasifica los objetos (Rojo, Verde, Azul), proyecta sus centroides a metros mediante modelo _pinhole_, publica sus marcos en **TF2** (`world` $\rightarrow$ `objeto_<color>`) y dibuja marcadores 3D en `/detected_markers`.
3. **`task_manager_fsm`** consulta las poses en **TF2**, resuelve la cinemática inversa analítica de 4 GDL con agarre vertical, ejecuta la rutina en 9 estados (`HOME`, `DETECTAR`, `APROXIMAR`, `TOMAR`, `TRANSPORTAR`, `SOLTAR`, `VERIFICAR`, `RECUPERACIÓN`, `FIN`), publica `/joint_states` y muestra el estado en `/fsm_state_marker`.
4. **`robot_state_publisher`** y **`rviz2`** renderizan el manipulador, los cubos detectados, el árbol TF y el estado de la FSM en tiempo real.

---

## 2. Requisitos del sistema e instalación

### Entorno probado

- **Sistema Operativo:** Ubuntu 24.04 LTS (sesión Xorg).
- **Distribución de ROS 2:** ROS 2 Jazzy Jalisco.

### Dependencias

Instala las librerías necesarias de visión artificial, aprendizaje automático y procesamiento Xacro:

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-xacro \
  ros-jazzy-cv-bridge \
  ros-jazzy-tf2-ros \
  ros-jazzy-rviz2 \
  ros-jazzy-rqt-image-view \
  ros-jazzy-rqt-graph \
  python3-opencv \
  python3-sklearn
```

---

## 3. Compilación desde un espacio de trabajo limpio

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
# Clona el repositorio aquí si aún no lo tienes:
# git clone <URL_DE_TU_REPOSITORIO> .

cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## 4. Ejecución del sistema (Lanzamiento unificado — RF8)

Todo el sistema (modelo del robot, cámara virtual, percepción con IA, máquina de estados con IK y RViz2) se inicia con un único comando:

```bash
cd ~/ros2_ws
source install/setup.bash
ros2 launch my_robot_bringup bringup.launch.py
```

> **Nota para máquinas virtuales (VirtualBox):** El archivo `bringup.launch.py` exporta automáticamente `QT_QPA_PLATFORM=xcb` y `LIBGL_ALWAYS_SOFTWARE=1` para garantizar la estabilidad gráfica de RViz2.

### Configuración visual en RViz2

Al abrirse RViz2, verifica los siguientes elementos en el panel **Displays**:

1. **Global Options $\rightarrow$ Fixed Frame:** `world`
2. **Add $\rightarrow$ RobotModel:** Description Topic en `/robot_description`
3. **Add $\rightarrow$ By topic $\rightarrow$ `/detected_markers`** (`MarkerArray`)
4. **Add $\rightarrow$ By topic $\rightarrow$ `/fsm_state_marker`** (`Marker`)
5. **Add $\rightarrow$ TF**

### Visualización de la cámara anotada (opcional)

En una segunda terminal:

```bash
export QT_QPA_PLATFORM=xcb
export LIBGL_ALWAYS_SOFTWARE=1
source /opt/ros/jazzy/setup.bash
ros2 run rqt_image_view rqt_image_view
```

Selecciona el tópico `/camera/image_annotated` para ver las etiquetas y probabilidades de la IA en tiempo real.

---

## 5. Comparación de Percepción: Clásico (HSV) vs. IA (MLP) — RF6

El nodo `ai_color_detector` entrena un perceptrón multicapa (`MLPClassifier`) con 600 muestras sintéticas perturbadas (variaciones de brillo, tinta ambiental y ruido gaussiano) y ejecuta una evaluación comparativa automática sobre 150 pruebas al iniciar:

| Método                         | Exactitud | Tiempo promedio / objeto | Fallas (de 150) |
| :----------------------------- | :-------: | :----------------------: | :-------------: |
| **Clásico (Segmentación HSV)** |   98.7%   |         0.050 ms         |        2        |
| **IA (Red Neuronal MLP)**      |   99.3%   |         0.351 ms         |        1        |

_(Si deseas ejecutar el sistema usando el detector clásico HSV en lugar del modelo de IA, cambia `executable='ai_color_detector'` por `executable='color_detector'` en `my_robot_bringup/launch/bringup.launch.py`)._

---

## 6. Diagnóstico y evidencias (RF7)

- **Grafo de nodos (`rqt_graph`):** Disponible en la carpeta de evidencias del repositorio (`docs/rqt_graph.png`).
- **Registro de corrida completa (`rosbag`):** Grabación de 93.04 s (9,751 mensajes en formato `mcap` incluyendo `/joint_states`, `/tf`, `/tf_static`, `/detected_objects`, `/detected_markers`, `/fsm_state_marker`, `/camera/camera_info` y `/camera/image_annotated`).
  - _Enlace de descarga (679.7 MiB):_ `https://drive.google.com/drive/folders/1S-lUNwOZEF8dN-n8rnZGj23-TWOkfQXT?usp=sharing`

Para inspeccionar o reproducir el _rosbag_:

```bash
ros2 bag info corrida_final_bag
ros2 bag play corrida_final_bag
```

---

## 7. Notas técnicas sobre el entorno de simulación

Debido a limitaciones de renderizado fuera de pantalla (_off-screen EGL / dri2_) del controlador virtual `VMSVGA` en VirtualBox sobre Ubuntu 24.04 con Gazebo Harmonic, se adoptaron dos decisiones de arquitectura documentadas en el reporte técnico:

1. **Sensor de cámara virtual (`virtual_camera`):** Emula el flujo estándar de `ros_gz_bridge` publicando `/camera/image_raw` y `/camera/camera_info` bajo el marco `camera_link` del URDF.
2. **Control cinemático directo:** La cinemática inversa analítica de 4 GDL interpola trayectorias articulares suaves publicando directamente en `/joint_states` para visualización y validación en RViz2.
