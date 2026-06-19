# camera_pose.py 
import cv2
import numpy as np
import pickle
import time

class CameraPoseEstimator:
    def __init__(self, camera_matrix=None, dist_coeffs=None):
        if camera_matrix is None:
            self.camera_matrix = np.array([
                [800, 0, 320],
                [0, 800, 240],
                [0, 0, 1]
            ], dtype=np.float32)
        else:
            self.camera_matrix = camera_matrix
            
        if dist_coeffs is None:
            self.dist_coeffs = np.zeros((4, 1))
        else:
            self.dist_coeffs = dist_coeffs
    
    def convert_matches_to_cv2(self, matches_data):
        """convert matches to cv2"""
        cv2_matches = []
        for match_dict in matches_data:
            match = cv2.DMatch()
            match.queryIdx = match_dict['queryIdx']
            match.trainIdx = match_dict['trainIdx']
            match.distance = match_dict['distance']
            match.imgIdx = match_dict['imgIdx']
            cv2_matches.append(match)
        return cv2_matches
    
    def estimate_pose_pair(self, features, pair):
        """estimate relative posr between two image"""
        idx1, idx2 = pair['idx1'], pair['idx2']
        
        # get key point
        kp1 = features[idx1]['keypoints']
        kp2 = features[idx2]['keypoints']
        
        # 将序列化的匹配转换回cv2.DMatch对象
        cv2_matches = self.convert_matches_to_cv2(pair['matches'])
        
        # extract point pairs
        pts1 = np.float32([kp1[m.queryIdx][0] for m in cv2_matches])
        pts2 = np.float32([kp2[m.trainIdx][0] for m in cv2_matches])
        
        # estimate base matrix
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 0.1, 0.99)
        
        if F is None:
            return None
        
        # save inner points
        pts1 = pts1[mask.ravel() == 1]
        pts2 = pts2[mask.ravel() == 1]
        
        if len(pts1) < 8:
            return None
        
        # estimate essential matrix
        E, mask = cv2.findEssentialMat(pts1, pts2, self.camera_matrix, 
                                      method=cv2.RANSAC, prob=0.999, threshold=1.0)
        
        if E is None:
            return None
        
        # restore posture form essential matrix
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, self.camera_matrix)
        
        return {
            'rotation': R,
            'translation': t,
            'essential_matrix': E,
            'inlier_points1': pts1,
            'inlier_points2': pts2,
            'inlier_count': np.sum(mask)
        }

def estimate_all_poses(features, image_pairs):
    """camera pose estimation for whole iamge pair"""
    print("camera pose estimation...")
    pose_estimator = CameraPoseEstimator()
    
    poses = {}
    successful_pairs = []
    total_pairs = len(image_pairs)
    
    for i, pair in enumerate(image_pairs):
        
        if i % 50 == 0:
            progress = (i / total_pairs) * 100
            print(f"progress: {i}/{total_pairs} ({progress:.1f}%)")
        
        pose_result = pose_estimator.estimate_pose_pair(features, pair)
        
        if pose_result is not None and pose_result['inlier_count'] > 10:
            pair_key = f"{pair['idx1']}_{pair['idx2']}"
            poses[pair_key] = pose_result
            successful_pairs.append(pair)
            
            if len(successful_pairs) <= 5:  # show the first 5 result
                print(f"图像对 {pair['filename1']} ↔ {pair['filename2']}: "
                      f"{pose_result['inlier_count']} inner point")
    
    print(f"\nsuccess in {len(successful_pairs)} pose estimation")
    return poses, successful_pairs

def main_pose_estimation():
    # load result
    try:
        with open('feature_matches.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("❌ no matched file,please run feature_matching.py first")
        return
    
    features = data['features']
    image_pairs = data['image_pairs']
    
    print(f"start esimation of image {len(image_pairs)} ...")
    
    # pose estimation
    start_time = time.time()
    poses, successful_pairs = estimate_all_poses(features, image_pairs)
    end_time = time.time()
    
    print(f"pose estimation finished，in: {end_time - start_time:.2f} S")
    
    # save result
    save_data = {
        'features': features,
        'image_pairs': successful_pairs,
        'poses': poses,
        'camera_matrix': np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
    }
    
    with open('camera_poses.pkl', 'wb') as f:
        pickle.dump(save_data, f)
    print("✅ camera pose saved as camera_poses.pkl")
    
    return poses, successful_pairs

if __name__ == "__main__":
    main_pose_estimation()
