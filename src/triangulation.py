# triangulation.py(fixed version)
import cv2
import numpy as np
import pickle
import time
import os

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    print("⚠️  fail to visualised point cloud, check open3d")

class FixedTriangulator:
    def __init__(self, camera_matrix):
        self.camera_matrix = camera_matrix
        self.focal_length = (camera_matrix[0, 0] + camera_matrix[1, 1]) / 2.0
    
    def triangulate_points_fixed(self, R1, t1, R2, t2, points1, points2):
        
        try:
            
            P1 = np.dot(self.camera_matrix, np.hstack([R1, t1]))
            P2 = np.dot(self.camera_matrix, np.hstack([R2, t2]))
            
            
            points4D = cv2.triangulatePoints(P1, P2, points1.T, points2.T)
            
            
            points3D = points4D[:3] / points4D[3]
            
            
            valid_mask = (
                (points4D[3] > 1e-8) &
                (points4D[3] > 0) &
                (np.abs(points3D[0]) < 1000) &
                (np.abs(points3D[1]) < 1000) &
                (np.abs(points3D[2]) < 1000) &
                (points3D[2] > 0.1)
            )
            
            valid_points3D = points3D[:, valid_mask].T
            
            return valid_points3D
            
        except Exception as e:
            print(f"error triangulation: {e}")
            return None
    
    def filter_valid_points(self, points3D, max_distance=10.0):
        
        if points3D is None or len(points3D) == 0:
            return np.array([])
        
        distances = np.linalg.norm(points3D, axis=1)
        
        
        valid_mask = (
            (distances < max_distance) &  
            (points3D[:, 2] > 0.1) &    
            (np.abs(points3D[:, 0]) < 5) & 
            (np.abs(points3D[:, 1]) < 5) &
            (points3D[:, 2] < 10)
        )
        
        return points3D[valid_mask]
    
    def create_fixed_point_cloud(self, features, image_pairs, poses):

        print("fixed traingulation ...")
        
        all_points_3d = []
        all_colors = []
        
        total_pairs = len(image_pairs)
        successful_pairs = 0
        
        # use the first image as referecnce frame
        ref_pose = {
            'rotation': np.eye(3),
            'translation': np.zeros((3, 1))
        }
        
        for i, pair in enumerate(image_pairs):
            if i % 50 == 0:
                progress = (i / total_pairs) * 100
                print(f"progress: {i}/{total_pairs} ({progress:.1f}%)")
            
            pair_key = f"{pair['idx1']}_{pair['idx2']}"
            
            if pair_key not in poses:
                continue
            
            pose = poses[pair_key]
            points1 = pose['inlier_points1']
            points2 = pose['inlier_points2']
            
            if len(points1) < 8:
                continue
            
            # triangulation
            points3D = self.triangulate_points_fixed(
                ref_pose['rotation'], ref_pose['translation'],
                pose['rotation'], pose['translation'],
                points1, points2
            )
            
            if points3D is None or len(points3D) == 0:
                continue
            
            # fill the significant point
            filtered_points = self.filter_valid_points(points3D, max_distance=5.0)
            
            if len(filtered_points) == 0:
                continue
            
            # get color
            try:
                img1 = cv2.imread(features[pair['idx1']]['image_path'])
                if img1 is None:
                    continue
                    
                colors = []
                
                for j, pt in enumerate(points1):
                    if j >= len(filtered_points):
                        break
                    x, y = int(pt[0]), int(pt[1])
                    if 0 <= x < img1.shape[1] and 0 <= y < img1.shape[0]:
                        color = img1[y, x] / 255.0
                        colors.append(color[::-1])  # BGR to RGB
                    else:
                        colors.append([0.5, 0.5, 0.5])
                
            
                colors = colors[:len(filtered_points)]
                
                all_points_3d.extend(filtered_points)
                all_colors.extend(colors)
                successful_pairs += 1
                
                if successful_pairs <= 3:  # show first few pair
                    print(f"  operation success: {pair['filename1']} ↔ {pair['filename2']} - {len(filtered_points)} 点")
                
            except Exception as e:
                print(f"error with color: {e}")
                continue
        
        print(f"operation success {successful_pairs}/{total_pairs} ")
        return np.array(all_points_3d), np.array(all_colors)

def normalize_point_cloud(points):
    """normalisation"""
    if len(points) == 0:
        return points, np.zeros(3), 1.0
    
    
    centroid = np.mean(points, axis=0)
    
    
    centered_points = points - centroid
    
    # scaling range
    max_range = np.max(np.linalg.norm(centered_points, axis=1))
    
    if max_range > 0:
        # normalisation
        normalized_points = centered_points / max_range
    else:
        normalized_points = centered_points
    
    return normalized_points, centroid, max_range

def save_point_cloud_ply(points, colors, filename="fixed_point_cloud.ply"):
    """save as"""
    if len(points) == 0:
        print("❌ no saving point")
        return False
    
    try:
        with open(filename, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for point, color in zip(points, colors):
                r = int(color[0] * 255)
                g = int(color[1] * 255)
                b = int(color[2] * 255)
                f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {r} {g} {b}\n")
        
        print(f"✅ point cloud saved in {filename}")
        return True
    except Exception as e:
        print(f"❌ error: {e}")
        return False

def main_fixed_triangulation():
    # data loading
    try:
        with open('camera_poses.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("❌ fail to find pose file")
        return
    
    features = data['features']
    image_pairs = data['image_pairs']
    poses = data['poses']
    camera_matrix = data['camera_matrix']
    
    print(f"general statistic:")
    print(f"  num of images: {len(features)}")
    print(f"  num of image pair: {len(image_pairs)}")
    print(f"  significant pose: {len(poses)}")
    
    # fixed triangulation
    triangulator = FixedTriangulator(camera_matrix)
    
    start_time = time.time()
    points_3d, colors = triangulator.create_fixed_point_cloud(features, image_pairs, poses)
    end_time = time.time()
    
    print(f"\nfixed triangulation in: {end_time - start_time:.2f} s")
    print(f"num of point clouds: {len(points_3d)}")
    
    if len(points_3d) > 0:
        
        normalized_points, centroid, scale = normalize_point_cloud(points_3d)
        
        print(f"point cloud statistic:")
        print(f"  centre: [{centroid[0]:.3f}, {centroid[1]:.3f}, {centroid[2]:.3f}]")
        print(f"  scaling factor: {scale:.3f}")
        
        
        save_point_cloud_ply(points_3d, colors, "fixed_point_cloud_raw.ply")
        
        
        save_point_cloud_ply(normalized_points, colors, "fixed_point_cloud_normalized.ply")
        
        
        print(f"\n📊 reconstructed statistics:")
        print(f"  total 3d points: {len(points_3d)}")
        
        if len(points_3d) > 0:
            x_range = (np.min(points_3d[:, 0]), np.max(points_3d[:, 0]))
            y_range = (np.min(points_3d[:, 1]), np.max(points_3d[:, 1]))
            z_range = (np.min(points_3d[:, 2]), np.max(points_3d[:, 2]))
            print(f" range of raw point cloud :")
            print(f"    X: {x_range[0]:.3f} 到 {x_range[1]:.3f}")
            print(f"    Y: {y_range[0]:.3f} 到 {y_range[1]:.3f}")
            print(f"    Z: {z_range[0]:.3f} 到 {z_range[1]:.3f}")
            
            # visualisation
            if OPEN3D_AVAILABLE:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(normalized_points)
                pcd.colors = o3d.utility.Vector3dVector(colors)
                
                print("show normalised point cloud...")
                o3d.visualization.draw_geometries([pcd])
    
    else:
        print("❌ no significant 3d point")
        # debug info
        print("\ndebug:")
        print("cehck pose")
        for i, (pair_key, pose) in enumerate(list(poses.items())[:3]):
            print(f"  pose {i+1}: {pair_key}")
            print(f"    rot matrix: {pose['rotation'].shape}")
            print(f"    trans vector: {pose['translation'].shape}")
            print(f"    inner points: {len(pose['inlier_points1'])}")
    
    return points_3d, colors

if __name__ == "__main__":
    main_fixed_triangulation()
