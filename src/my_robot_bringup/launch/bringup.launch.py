import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    desc_pkg = get_package_share_directory('my_robot_description')
    xacro_file = os.path.join(desc_pkg, 'urdf', 'my_robot.urdf.xacro')
    robot_desc = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        # Variables gráficas para evitar fallos en VirtualBox
        SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb'),
        SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1'),

        # 1. Modelo del robot
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_desc}],
        ),

        # 2. Cámara virtual (imagen + camera_info)
        Node(
            package='my_robot_vision',
            executable='virtual_camera',
            output='screen',
        ),

        # 3. Percepción con IA (cambia a 'color_detector' si quieres lanzar HSV)
        Node(
            package='my_robot_vision',
            executable='ai_color_detector',
            output='screen',
        ),

        # 4. Máquina de estados (FSM 9 estados + IK 4 GDL)
        Node(
            package='my_robot_task',
            executable='task_manager',
            output='screen',
        ),

        # 5. Visualizador RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            output='screen',
        ),
    ])
