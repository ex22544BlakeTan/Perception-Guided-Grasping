from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'sensingcw'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'data/pointclouds'), glob('data/pointclouds/*.ply')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your-email@example.com',
    description='3D Reconstruction and Grasping for Robotic Manipulation',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pointcloud_processor = sensingcw.pointcloud_processor:main',
            'grasping_detector = sensingcw.grasping_detector:main',
            'grasp_executor = sensingcw.grasp_executor:main',
        ],
    },
)
