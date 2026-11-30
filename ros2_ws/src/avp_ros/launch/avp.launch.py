from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = LaunchConfiguration("config")
    host = LaunchConfiguration("carla_host")
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value="configs/pipeline.yaml"),
        DeclareLaunchArgument("carla_host", default_value="localhost"),
        Node(package="avp_ros", executable="carla_camera", name="carla_camera", output="screen",
             parameters=[{"host": host, "fps": 20.0, "fov": 90.0, "width": 1280, "height": 720}]),
        Node(package="avp_ros", executable="perception", name="avp_perception", output="screen",
             parameters=[{"config": config, "camera_height_m": 1.6}]),
        Node(package="avp_ros", executable="control", name="avp_control", output="screen"),
    ])
