from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='sensingcw',
            executable='pointcloud_processor',
            name='pointcloud_processor',
            output='screen',
            parameters=['config/params.yaml']
        ),
        Node(
            package='sensingcw',
            executable='grasping_detector',
            name='grasping_detector',
            output='screen',
            parameters=['config/params.yaml']
        ),
    ])
