#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import Point, Pose, PoseArray, Vector3
from std_msgs.msg import Header, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
import numpy as np
import struct
from scipy.spatial import KDTree
from scipy import stats

class AdvancedGraspingDetector(Node):
    def __init__(self):
        super().__init__('grasping_detector')
        
        
        self.pointcloud_sub = self.create_subscription(
            PointCloud2,
            '/reconstructed_pointcloud',
            self.pointcloud_callback,
            10
        )
        
        # publish grasping pose
        self.grasp_poses_pub = self.create_publisher(PoseArray, '/grasping_poses', 10)
        self.grasp_markers_pub = self.create_publisher(MarkerArray, '/grasping_markers', 10)
        
        self.declare_parameter('min_points', 50)
        self.declare_parameter('max_grasp_distance', 2.0)
        self.declare_parameter('gripper_width', 0.08)
        self.declare_parameter('approach_distance', 0.1)
        self.declare_parameter('curvature_threshold', 0.1)
        self.declare_parameter('density_threshold', 0.05)
        
        self.last_points = None
        self.last_normals = None
        self.last_curvatures = None
        
        self.get_logger().info('Grasping detector on ...')
        
    def pointcloud_callback(self, msg):
        self.get_logger().info('pointcloud recieved...')
        
        # transform fromat
        points = self.pointcloud2_to_numpy(msg)
        if points is None or len(points) < self.get_parameter('min_points').value:
            self.get_logger().warning('not enough point cloud data')
            return
        
        #complete grasping detection loop
        grasp_poses, grasp_scores = self.advanced_grasp_detection(points)
        
        # publish the result
        self.publish_grasping_poses(grasp_poses, grasp_scores)
        self.publish_grasp_markers(grasp_poses, grasp_scores)
        
    def pointcloud2_to_numpy(self, pointcloud_msg):
        try:
            points = []
            colors = []
            point_step = pointcloud_msg.point_step
            point_data = pointcloud_msg.data
            
            for i in range(pointcloud_msg.width):
                offset = i * point_step
                x = struct.unpack('f', point_data[offset:offset+4])[0]
                y = struct.unpack('f', point_data[offset+4:offset+8])[0]
                z = struct.unpack('f', point_data[offset+8:offset+12])[0]
                points.append([x, y, z])
                
                
                if point_step >= 16:  
                    try:
                        rgb = struct.unpack('I', point_data[offset+12:offset+16])[0]
                        r = ((rgb >> 16) & 0xFF) / 255.0
                        g = ((rgb >> 8) & 0xFF) / 255.0
                        b = (rgb & 0xFF) / 255.0
                        colors.append([r, g, b])
                    except:
                        colors.append([0.5, 0.5, 0.5])
            
            return np.array(points)
        except Exception as e:
            self.get_logger().error(f'fail to extract point cloud: {e}')
            return None
    
    def advanced_grasp_detection(self, points):
        grasp_poses = []
        grasp_scores = []
        
        if len(points) < 10:
            return grasp_poses, grasp_scores
        
        processed_points = self.preprocess_pointcloud(points)
        normals = self.estimate_normals(processed_points)
        curvatures = self.compute_curvature(processed_points, normals)
        segments = self.segment_pointcloud(processed_points, normals, curvatures)
        grasp_candidates = self.generate_grasp_candidates(processed_points, normals, curvatures, segments)
        for candidate in grasp_candidates:
            score = self.evaluate_grasp_quality(candidate, processed_points, normals)
            if score > 0.3:  # mass valve value
                grasp_pose = self.create_advanced_grasp_pose(candidate, score)
                grasp_poses.append(grasp_pose)
                grasp_scores.append(score)
        
        
        if grasp_poses:
            sorted_indices = np.argsort(grasp_scores)[::-1]
            grasp_poses = [grasp_poses[i] for i in sorted_indices]
            grasp_scores = [grasp_scores[i] for i in sorted_indices]
            
            
            grasp_poses = grasp_poses[:5]
            grasp_scores = grasp_scores[:5]
        
        self.get_logger().info(f' {len(grasp_poses)} high quality grasping point obtained')
        for i, score in enumerate(grasp_scores):
            self.get_logger().info(f'  point {i+1}: quality {score:.3f}')
        
        return grasp_poses, grasp_scores
    
    def preprocess_pointcloud(self, points):
        """pre-process for pointcloud"""
        tree = KDTree(points)
        distances, _ = tree.query(points, k=5)
        mean_distances = np.mean(distances, axis=1)
        threshold = np.percentile(mean_distances, 95)
        inlier_mask = mean_distances < threshold
        filtered_points = points[inlier_mask]
        centroid = np.mean(filtered_points, axis=0)
        centered_points = filtered_points - centroid
        
        return centered_points
    
    def estimate_normals(self, points, k=15):
        """estimate pointcloud normals"""
        normals = np.zeros_like(points)
        tree = KDTree(points)
        
        for i, point in enumerate(points):
            
            distances, indices = tree.query(point, k=k)
            neighbors = points[indices]
            covariance = np.cov(neighbors.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            normal = eigenvectors[:, 0]
            if np.dot(normal, point) > 0:
                normal = -normal
            
            normals[i] = normal
        
        return normals
    
    def compute_curvature(self, points, normals, k=10):
        """compute the curvature of point cloud based on normals changed"""
        curvatures = np.zeros(len(points))
        tree = KDTree(points)
        
        for i, point in enumerate(points):
            distances, indices = tree.query(point, k=k)
            neighbors = points[indices]
            neighbor_normals = normals[indices]
            normal_variation = np.std(neighbor_normals, axis=0)
            curvature = np.linalg.norm(normal_variation)
            curvatures[i] = curvature
        
        # normalisation
        if np.max(curvatures) > 0:
            curvatures = curvatures / np.max(curvatures)
        
        return curvatures
    
    def segment_pointcloud(self, points, normals, curvatures):
        """segmentation of pointcloud"""
        segments = []
        curvature_threshold = self.get_parameter('curvature_threshold').value
        flat_mask = curvatures < curvature_threshold
        
        if np.any(flat_mask):
            segments.append({
                'points': points[flat_mask],
                'type': 'flat_surface',
                'quality': 0.8
            })
        
        # high curvature -> segmentation
        edge_mask = curvatures > 0.5
        if np.any(edge_mask):
            segments.append({
                'points': points[edge_mask],
                'type': 'edge',
                'quality': 0.6
            })
        
        return segments
    
    def generate_grasp_candidates(self, points, normals, curvatures, segments):
        """generate candidates points"""
        candidates = []
        
        # 1. Capture on flat area
        for segment in segments:
            if segment['type'] == 'flat_surface':
                segment_points = segment['points']
                if len(segment_points) > 10:
                    centroid = np.mean(segment_points, axis=0)
                    candidates.append({
                        'position': centroid,
                        'normal': np.mean(normals, axis=0),
                        'type': 'surface_grasp',
                        'region_points': segment_points
                    })
        
        # 2. Capture based on principle analysis
        if len(points) > 20:
            pca_grasps = self.pca_based_grasp(points, normals)
            candidates.extend(pca_grasps)
        
        # 3. raised area capture
        prominence_grasps = self.prominence_based_grasp(points, normals)
        candidates.extend(prominence_grasps)
        
        return candidates
    
    def pca_based_grasp(self, points, normals):
        grasps = []
        
        # compute main element
        covariance = np.cov(points.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        sorted_indices = np.argsort(eigenvalues)[::-1]
        principal_axes = eigenvectors[:, sorted_indices]
        
        for i in range(min(3, len(principal_axes))):
            axis = principal_axes[:, i]
            
            projections = points.dot(axis)
            min_proj, max_proj = np.min(projections), np.max(projections)
            
            for proj_value in [min_proj, max_proj]:
                mask = np.abs(projections - proj_value) < 0.1
                if np.any(mask):
                    region_points = points[mask]
                    candidate_pos = np.mean(region_points, axis=0)
                    
                    
                    grasp_normal = axis
                    if i == 0: 
                        grasp_type = 'side_grasp'
                    else:  
                        grasp_type = 'top_grasp'
                    
                    grasps.append({
                        'position': candidate_pos,
                        'normal': grasp_normal,
                        'type': grasp_type,
                        'region_points': region_points
                    })
        
        return grasps
    
    def prominence_based_grasp(self, points, normals):
        
        grasps = []
        centroid = np.mean(points, axis=0)
        distances = np.linalg.norm(points - centroid, axis=1)
        prominence_threshold = np.percentile(distances, 80)
        prominent_mask = distances > prominence_threshold
        
        if np.any(prominent_mask):
            prominent_points = points[prominent_mask]
            prominent_normals = normals[prominent_mask]
            
            # generate grasping candidate for each salient point
            for i, point in enumerate(prominent_points[:3]):  # get the first 3 one
                normal = prominent_normals[i]
                
                grasps.append({
                    'position': point,
                    'normal': normal,
                    'type': 'prominent_grasp',
                    'region_points': np.array([point])
                })
        
        return grasps
    
    def evaluate_grasp_quality(self, candidate, points, normals):
        
        score = 0.0
        position = candidate['position']
        normal = candidate['normal']
        grasp_type = candidate['type']
        
        # 1. Reachable(based on position)
        distance = np.linalg.norm(position)
        reachability_score = max(0, 1.0 - distance / 2.0)
        
        # 2. Robustness
        if 'region_points' in candidate:
            region_normals = normals[
                np.linalg.norm(points - position, axis=1) < 0.1
            ]
            if len(region_normals) > 0:
                normal_consistency = np.abs(np.dot(
                    np.mean(region_normals, axis=0), normal
                ))
                stability_score = normal_consistency
            else:
                stability_score = 0.5
        else:
            stability_score = 0.5
        
        type_weights = {
            'surface_grasp': 0.9,
            'side_grasp': 0.8,
            'top_grasp': 0.7,
            'prominent_grasp': 0.6,
            'edge': 0.5
        }
        type_weight = type_weights.get(grasp_type, 0.5)
        
        score = (reachability_score * 0.3 + 
                stability_score * 0.4 + 
                type_weight * 0.3)
        
        return min(1.0, max(0.0, score))
    
    def create_advanced_grasp_pose(self, candidate, score):
        pose = Pose()
        position = candidate['position']
        normal = candidate['normal']
        grasp_type = candidate['type']
        
        # set position
        pose.position.x = float(position[0])
        pose.position.y = float(position[1])
        pose.position.z = float(position[2])
        
        if grasp_type == 'top_grasp':
            # up to down
            pose.orientation.x = 0.707
            pose.orientation.w = 0.707
        elif grasp_type == 'side_grasp':
            # side:along normal
            pose.orientation.x = normal[0]
            pose.orientation.y = normal[1]
            pose.orientation.z = normal[2]
            pose.orientation.w = 1.0
        else:
            # defaut as normal direction
            pose.orientation.x = normal[0]
            pose.orientation.y = normal[1]
            pose.orientation.z = normal[2]
            pose.orientation.w = 1.0
        
        return pose
    
    def publish_grasping_poses(self, grasp_poses, grasp_scores):
        """publish grasping pose"""
        pose_array = PoseArray()
        pose_array.header = Header()
        pose_array.header.stamp = self.get_clock().now().to_msg()
        pose_array.header.frame_id = "world"
        pose_array.poses = grasp_poses
        
        self.grasp_poses_pub.publish(pose_array)
        
        if grasp_scores:
            best_score = max(grasp_scores)
            self.get_logger().info(f'publish {len(grasp_poses)} grasping pose with score: {best_score:.3f}')
    
    def publish_grasp_markers(self, grasp_poses, grasp_scores):
        """grasping marker visualisation"""
        marker_array = MarkerArray()
        
        for i, (pose, score) in enumerate(zip(grasp_poses, grasp_scores)):
            marker = Marker()
            marker.header.frame_id = "world"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "grasp_points"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            
            marker.pose.position = pose.position
            marker.pose.orientation.w = 1.0
            
            
            if score > 0.7:
                color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.8)  # green-high
            elif score > 0.5:
                color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=0.8)  # yellow-mid
            else:
                color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.8)  # red-low
            
            marker.color = color
            marker.scale = Vector3(x=0.05, y=0.05, z=0.05)
            
            marker_array.markers.append(marker)
            
            # direction marker
            direction_marker = Marker()
            direction_marker.header.frame_id = "world"
            direction_marker.header.stamp = self.get_clock().now().to_msg()
            direction_marker.ns = "grasp_directions"
            direction_marker.id = i
            direction_marker.type = Marker.ARROW
            direction_marker.action = Marker.ADD
            
            direction_marker.pose = pose
            direction_marker.color = color
            direction_marker.scale = Vector3(x=0.1, y=0.02, z=0.02)
            
            marker_array.markers.append(direction_marker)
        
        self.grasp_markers_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = AdvancedGraspingDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('grasping_detector close')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
