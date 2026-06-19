#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
import numpy as np
import struct
from pathlib import Path
import os

class AdvancedPointCloudProcessor(Node):
    def __init__(self):
        super().__init__('pointcloud_processor')
        
        # ply path finding
        self.pointcloud_path = self.find_pointcloud_file('fixed_point_cloud_normalized.ply')
        self.raw_pointcloud_path = self.find_pointcloud_file('fixed_point_cloud_raw.ply')
        
        # publisher
        self.pointcloud_pub = self.create_publisher(PointCloud2, '/reconstructed_pointcloud', 10)
        self.raw_pointcloud_pub = self.create_publisher(PointCloud2, '/raw_pointcloud', 10)
        
        self.declare_parameter('publish_rate', 1.0)
        self.declare_parameter('point_size', 0.01)
        self.declare_parameter('use_raw_data', False)
        
        # timer
        publish_rate = self.get_parameter('publish_rate').value
        self.timer = self.create_timer(1.0/publish_rate, self.publish_pointcloud)
        
        # pointcloud loading
        self.real_points, self.real_colors = self.load_real_pointcloud()
        self.raw_points, self.raw_colors = self.load_raw_pointcloud()
        
        self.get_logger().info('point cloud processor started')
        self.get_logger().info(f'Point cloud file path: {self.pointcloud_path}')
        self.get_logger().info(f'Loaded real point cloud: {len(self.real_points) if self.real_points is not None else 0} 个点')
        self.get_logger().info(f'Loaded raw point cloud: {len(self.raw_points) if self.raw_points is not None else 0} 个点')

    def find_pointcloud_file(self, filename):
        """try different path to find ply files"""
        possible_paths = []
        package_install_path = Path(__file__).resolve().parent.parent.parent / 'share' / 'sensingcw'
        possible_paths.append(package_install_path / 'data' / 'pointclouds' / filename)
        package_source_path = Path(__file__).resolve().parent.parent.parent.parent / 'src' / 'sensingcw'
        possible_paths.append(package_source_path / 'data' / 'pointclouds' / filename)
    
        possible_paths.append(Path.home() / 'ros2_ws' / 'install' / 'sensingcw' / 'share' / 'sensingcw' / 'data' / 'pointclouds' / filename)
        possible_paths.append(Path.home() / 'ros2_ws' / 'src' / 'sensingcw' / 'data' / 'pointclouds' / filename)
        
        current_package_path = Path(__file__).resolve().parent
        possible_paths.append(current_package_path / 'data' / 'pointclouds' / filename)
        possible_paths.append(Path.cwd() / filename)
        
        self.get_logger().info(f'finding: {filename}')
        found_path = None
        
        for i, path in enumerate(possible_paths):
            exists = path.exists()
            status = "true" if exists else "false "
            self.get_logger().info(f'path {i+1}: {path} - {status}')
            
            if exists and found_path is None:
                found_path = path
                self.get_logger().info(f'path using: {path}')
        
        if found_path:
            self.get_logger().info(f'ply files in: {found_path}')
            return str(found_path)
        else:
            self.get_logger().error(f'Not found: {filename}')
            return None
    
    def load_real_pointcloud(self):
        """Load normalized real point cloud data"""
        try:
            if self.pointcloud_path is None or not os.path.exists(self.pointcloud_path):
                self.get_logger().warning('ply file not found, using raw data')
                return self.create_fallback_pointcloud()
            
            self.get_logger().info(f'pointcloud data loading: {self.pointcloud_path}')
            points, colors = self.parse_ply_file(self.pointcloud_path)
            
            if points is None or len(points) == 0:
                self.get_logger().warning('normalised ply file is empty，using raw data')
                return self.create_fallback_pointcloud()
            
            self.get_logger().info(f'normalised point cloud file loaded: {len(points)}')
            return points, colors
            
        except Exception as e:
            self.get_logger().error(f'fail to load normalised point cloud file: {e}')
            return self.create_fallback_pointcloud()
    
    def load_raw_pointcloud(self):
        """load original point cloud file"""
        try:
            if self.raw_pointcloud_path is None or not os.path.exists(self.raw_pointcloud_path):
                self.get_logger().warning('file does not exist')
                return None, None
            
            points, colors = self.parse_ply_file(self.raw_pointcloud_path)
            
            if points is not None and len(points) > 0:
                self.get_logger().info(f'original point cloud loaded: {len(points)} ')
            
            return points, colors
            
        except Exception as e:
            self.get_logger().warning(f'fail to load original point cloud file: {e}')
            return None, None
    
    def parse_ply_file(self, file_path):
        """manually parse ply file"""
        try:
            points = []
            colors = []
            
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            
            header_end = 0
            vertex_count = 0
            has_color = False
            
            for i, line in enumerate(lines):
                if 'element vertex' in line:
                    vertex_count = int(line.split()[-1])
                elif 'property red' in line or 'property r' in line:
                    has_color = True
                elif 'end_header' in line:
                    header_end = i + 1
                    break
            
            if vertex_count == 0:
                self.get_logger().error('fail to analyse vertex count')
                return None, None
            
            # Parse vertex data
            for i in range(header_end, header_end + vertex_count):
                if i >= len(lines):
                    break
                    
                values = lines[i].strip().split()
                if len(values) >= 3:
                    try:
                        x = float(values[0])
                        y = float(values[1])
                        z = float(values[2])
                        points.append([x, y, z])
                        
                        if has_color and len(values) >= 6:
                            r = float(values[3]) / 255.0
                            g = float(values[4]) / 255.0
                            b = float(values[5]) / 255.0
                            colors.append([r, g, b])
                        else:
                            height = z if len(points) == 1 else max(p[2] for p in points)
                            normalized_z = z / height if height > 0 else 0.5
                            r = normalized_z
                            g = 0.5
                            b = 1.0 - normalized_z
                            colors.append([r, g, b])
                            
                    except (ValueError, IndexError) as e:
                        self.get_logger().warning(f'fail to load vertex data: {e}')
                        continue
            
            return np.array(points), np.array(colors)
            
        except Exception as e:
            self.get_logger().error(f'fail to analyse ply file: {e}')
            return None, None
    
    def create_fallback_pointcloud(self):
        
        
        points = []
        colors = []
        
        
        for x in np.linspace(-0.2, 0.2, 5):
            for y in np.linspace(-0.2, 0.2, 5):
                for z in np.linspace(0, 0.4, 4):
                    points.append([x, y, z])
                    
                    r = (x + 0.2) / 0.4
                    g = (y + 0.2) / 0.4
                    b = z / 0.4
                    colors.append([r, g, b])
        
        return np.array(points), np.array(colors)
    
    def numpy_to_pointcloud2(self, points, colors, frame_id="world"): 
        if points is None or len(points) == 0:
            points = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
            colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
        
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = frame_id  
        
        
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        
        
        points_structured = []
        for i, point in enumerate(points):
            x, y, z = point
            
           
            if colors is not None and i < len(colors):
                r, g, b = colors[i]
                r = max(0.0, min(1.0, r))
                g = max(0.0, min(1.0, g))
                b = max(0.0, min(1.0, b))
            else:
                r, g, b = 0.5, 0.5, 0.5  # 
            
            
            rgb = struct.unpack('I', struct.pack('BBBB', 
                int(b * 255), int(g * 255), int(r * 255), 0))[0]
            points_structured.append([x, y, z, rgb])
        
        
        points_array = np.array(points_structured, dtype=np.float32)
        
        
        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = len(points_array)
        msg.fields = fields
        msg.is_bigendian = False
        msg.point_step = 16  # 
        msg.row_step = msg.point_step * msg.width
        msg.data = points_array.tobytes()
        msg.is_dense = True  # 
        
        self.get_logger().info(f'point cloud published: {len(points_array)} points to frame {frame_id} ')
        
        return msg
    
    def publish_pointcloud(self):
        use_raw = self.get_parameter('use_raw_data').value
        
        if use_raw and self.raw_points is not None:
            # publish through world frame
            msg = self.numpy_to_pointcloud2(self.raw_points, self.raw_colors, "world")
            self.raw_pointcloud_pub.publish(msg)
        else:
            if self.real_points is not None:
                msg = self.numpy_to_pointcloud2(self.real_points, self.real_colors, "world")
                self.pointcloud_pub.publish(msg)
            else:
                self.get_logger().warning('no point cloud data')

def main(args=None):
    rclpy.init(args=args)
    node = AdvancedPointCloudProcessor()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('point cloud processor stopped')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
