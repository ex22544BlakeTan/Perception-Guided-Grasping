# feature_matching.py 
import cv2
import numpy as np
import pickle
import matplotlib.pyplot as plt
import time

class FeatureMatcher:
    def __init__(self, method='BF', matching_ratio=0.75):
        self.matching_ratio = matching_ratio
        
        if method == 'BF':
            # using hamming distance to ORB and L2 to SIFT
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        elif method == 'FLANN':
            # FLANN params
            if method == 'ORB':
                FLANN_INDEX_LSH = 6
                index_params = dict(algorithm=FLANN_INDEX_LSH,
                                  table_number=6,
                                  key_size=12,
                                  multi_probe_level=1)
            else:
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
    
    def match_features(self, descriptors1, descriptors2):
        """match features"""
        if descriptors1 is None or descriptors2 is None:
            return []
        
        # knn matching
        matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.matching_ratio * n.distance:
                    good_matches.append(m)
        
        return good_matches
    
    def convert_matches_to_serializable(self, matches):
        """Transform cv2.DMatch item to sequence dictionary"""
        serializable_matches = []
        for match in matches:
            serializable_matches.append({
                'queryIdx': match.queryIdx,
                'trainIdx': match.trainIdx,
                'distance': match.distance,
                'imgIdx': match.imgIdx
            })
        return serializable_matches
    
    def find_image_pairs(self, features, min_matches=20):
        """find all possible couple image"""
        print("couple finding...")
        image_pairs = []
        total_pairs = len(features) * (len(features) - 1) // 2
        current_pair = 0
        
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                current_pair += 1
                
                # show real time progress
                if current_pair % 50 == 0:
                    progress = (current_pair / total_pairs) * 100
                    print(f"progress: {current_pair}/{total_pairs} ({progress:.1f}%)")
                
                matches = self.match_features(
                    features[i]['descriptors'], 
                    features[j]['descriptors']
                )
                
                if len(matches) >= min_matches:
                    # transformed to sequence format
                    serializable_matches = self.convert_matches_to_serializable(matches)
                    
                    image_pairs.append({
                        'idx1': i,
                        'idx2': j,
                        'matches': serializable_matches,  
                        'match_count': len(matches),
                        'filename1': features[i]['filename'],
                        'filename2': features[j]['filename']
                    })
        
        
        image_pairs.sort(key=lambda x: x['match_count'], reverse=True)
        return image_pairs

def convert_matches_to_cv2(matches_data, features, pair):
    cv2_matches = []
    for match_dict in matches_data:
        match = cv2.DMatch()
        match.queryIdx = match_dict['queryIdx']
        match.trainIdx = match_dict['trainIdx']
        match.distance = match_dict['distance']
        match.imgIdx = match_dict['imgIdx']
        cv2_matches.append(match)
    return cv2_matches

def visualize_matches(features, pair, max_display=5):
    """visualised matching result"""
    if max_display <= 0:
        return
        
    img1 = cv2.imread(features[pair['idx1']]['image_path'])
    img2 = cv2.imread(features[pair['idx2']]['image_path'])
    
    # key point format exchange
    kp1 = [cv2.KeyPoint(x=pt[0], y=pt[1], size=size, angle=angle, response=response, octave=octave)
           for pt, size, angle, response, octave in features[pair['idx1']]['keypoints']]
    kp2 = [cv2.KeyPoint(x=pt[0], y=pt[1], size=size, angle=angle, response=response, octave=octave)
           for pt, size, angle, response, octave in features[pair['idx2']]['keypoints']]
    
    cv2_matches = convert_matches_to_cv2(pair['matches'], features, pair)
    # visualised matching
    match_img = cv2.drawMatches(
        img1, kp1, img2, kp2, 
        cv2_matches[:50], None,  
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    
    plt.figure(figsize=(15, 8))
    plt.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
    plt.title(f"Matches: {pair['filename1']} vs {pair['filename2']}\nMatch Count: {pair['match_count']}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def main_matching():
    # load feature.pkl
    try:
        with open('features.pkl', 'rb') as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("❌ no feature file,please run feature_extraction.py ")
        return
    
    features = data['features']
    print(f"load {len(features)} features of image")
    
    
    matcher = FeatureMatcher(method='BF', matching_ratio=0.75)
    
    
    start_time = time.time()
    image_pairs = matcher.find_image_pairs(features, min_matches=15)
    end_time = time.time()
    
    print(f"\nmatched finished，: {end_time - start_time:.2f} s")
    print(f" {len(image_pairs)} couple images found")
    
    if image_pairs:
        # count for debugging
        match_counts = [pair['match_count'] for pair in image_pairs]
        print(f"avg num of matched pair: {np.mean(match_counts):.1f}")
        print(f"max num of matched pair: {max(match_counts)}")
        print(f"min num of matched pair: {min(match_counts)}")
        
        # visualisation
        print("\nvisualisatoin fro first few pair...")
        for i, pair in enumerate(image_pairs[:3]):
            print(f"pairs {i+1}: {pair['filename1']} ↔ {pair['filename2']} ({pair['match_count']} 个匹配)")
            visualize_matches(features, pair, max_display=3-i)
        
        # save mathicng result as serquence
        save_data = {
            'features': features,
            'image_pairs': image_pairs,
            'matching_params': {
                'method': 'BF',
                'matching_ratio': 0.75,
                'min_matches': 15
            }
        }
        
        with open('feature_matches.pkl', 'wb') as f:
            pickle.dump(save_data, f)
        print("✅ result saved as feature_matches.pkl")
    
    return image_pairs, features


def load_matches():
    """load date and recover cv2.DMatch item"""
    try:
        with open('feature_matches.pkl', 'rb') as f:
            data = pickle.load(f)
        
        
        for pair in data['image_pairs']:
            pair['cv2_matches'] = convert_matches_to_cv2(pair['matches'], data['features'], pair)
        
        return data
    except FileNotFoundError:
        print("❌ cant find matched file")
        return None

if __name__ == "__main__":
    main_matching()
