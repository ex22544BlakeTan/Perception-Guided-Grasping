# feature_extraction.py
import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import gc

class YCBMaskFeatureExtractor:
    def __init__(self, method='ORB', max_features=1000):
        self.max_features = max_features
        #Here using ORB to process the image for next part
        if method == 'ORB':
            # ORB parameters
            self.detector = cv2.ORB_create(
                nfeatures=max_features,
                scaleFactor=1.2,
                nlevels=8,
                edgeThreshold=31,
                firstLevel=0,
                WTA_K=2,
                scoreType=cv2.ORB_HARRIS_SCORE,
                patchSize=31,
                fastThreshold=20
            )
        elif method == 'SIFT':
            self.detector = cv2.SIFT_create(nfeatures=max_features)
    
    def load_ycb_mask(self, image_path, mask_folder):
        """Load YCB mask"""
        filename = os.path.basename(image_path)
        name_without_ext = os.path.splitext(filename)[0]
        
        
        mask_patterns = [
            f"{name_without_ext}_mask.pbm",
            f"{name_without_ext}_mask.png",
            f"{name_without_ext}_mask.jpg",
            f"{name_without_ext}.mask.png",
            f"mask_{name_without_ext}.png",
        ]
        
        for pattern in mask_patterns:
            mask_path = os.path.join(mask_folder, pattern)
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:

                    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                    print(f"    ✅ mask file found: {os.path.basename(mask_path)} (尺寸: {mask.shape})")
                    return mask
        
        print(f"    ❌ cant find mask file: {filename}")
        return None

    def debug_mask_application(self, image, mask, filename):
        """mask application dedebugging"""
        if mask is None:
            return
            
        print(f"    Debug Mask:")
        print(f"      image size: {image.shape}")
        print(f"      Mask size: {mask.shape}")
        print(f"      Mask pixel: {np.sum(mask > 0)}")
        print(f"      Mask range: [{np.min(mask)}, {np.max(mask)}]")
        
        
        if image.shape[:2] != mask.shape:
            print(f"    ⚠️ unmatched mask and image: {image.shape[:2]}, Mask: {mask.shape}")
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
            
        
        return mask

    def preprocess_image(self, image, mask=None):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if mask is not None:
            
            print(f"Preprocessing: number of pixels in the target area using mask: {np.sum(mask > 0)}")
            
            
            result = gray.copy()
            
            
            masked_region = cv2.bitwise_and(gray, gray, mask=mask)
            if np.sum(masked_region > 0) > 100:  
                clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
                enhanced_region = clahe.apply(masked_region)
                
                result[mask > 0] = enhanced_region[mask > 0]
                
            
            return result
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(gray)

    def extract_features_with_mask_focus(self, image, image_path, mask_folder):
        """extration focused on mask region"""
        # load the mask
        mask = self.load_ycb_mask(image_path, mask_folder)
        
        if mask is not None:
            # call the mask
            mask = self.debug_mask_application(image, mask, os.path.basename(image_path))
            
            mask_pixels = np.sum(mask > 0)
            total_pixels = mask.shape[0] * mask.shape[1]
            mask_ratio = mask_pixels / total_pixels
            
            print(f"    Mask account: {mask_pixels}/{total_pixels} 像素 ({mask_ratio:.3%})")
            
            if mask_ratio < 0.01:
                print("    ⚠️ Mask is too small")
                mask = None
            elif mask_ratio > 0.95:
                print("    ⚠️ mask is too large")
                mask = None
        
        processed = self.preprocess_image(image, mask)
        
        # extration
        if mask is not None:
            print("    🎯 extracting in mask region...")
            keypoints, descriptors = self.detector.detectAndCompute(processed, mask)
            method_used = "mask区域"
        else:
            print("    🌐 extracting in full image...")
            keypoints, descriptors = self.detector.detectAndCompute(processed, None)
            method_used = "全图"
        
        print(f"    {method_used}feature: {len(keypoints)}")
        
        # spare strategy
        if len(keypoints) < 15 and mask is not None:
            print("    ⚠️ Insufficient feature points; attempt full pic detection + mask filtering.")
            
            # full image extraction + mask filtering
            all_keypoints, all_descriptors = self.detector.detectAndCompute(processed, None)
            
            if all_keypoints and all_descriptors is not None:
                filtered_kp = []
                filtered_desc = []
                
                for kp, desc in zip(all_keypoints, all_descriptors):
                    x, y = int(kp.pt[0]), int(kp.pt[1])
                    if (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and 
                        mask[y, x] > 0):
                        filtered_kp.append(kp)
                        filtered_desc.append(desc)
                
                if filtered_kp:
                    keypoints = filtered_kp
                    descriptors = np.array(filtered_desc)
                    print(f"    interest point after filting: {len(keypoints)}个")
                    method_used = "full pic+mask"
        
        
        if descriptors is None or len(keypoints) < 10:
            print("    ❌ Feature points insufficient; re-detect using relaxed param.")
            backup_detector = cv2.ORB_create(nfeatures=300, fastThreshold=7)
            keypoints, descriptors = backup_detector.detectAndCompute(processed, None)
            method_used = "loose param"
            print(f"    final interest point: {len(keypoints)}")
        
        # chossing best interest point
        if len(keypoints) > self.max_features:
            responses = [kp.response for kp in keypoints]
            idxs = np.argsort(responses)[-self.max_features:]
            keypoints = [keypoints[i] for i in idxs]
            if descriptors is not None:
                descriptors = descriptors[idxs]
        
        return keypoints, descriptors, mask is not None, mask, method_used

def process_images_focused(image_folder, mask_folder, batch_size=15, method='ORB'):
    """focus on target extraction"""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    
    for extension in image_extensions:
        image_paths.extend(glob.glob(os.path.join(image_folder, extension)))
    
    image_paths.sort()
    print(f" {len(image_paths)} pic found")
    print(f"extraction methods: {method}")
    print("=" * 60)
    
    extractor = YCBMaskFeatureExtractor(method=method, max_features=800)
    all_features = []
    stats = {
        'total_processed': 0,
        'successful': 0,
        'with_mask': 0,
        'methods_used': {}
    }
    
    for i, path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] process: {os.path.basename(path)}")
        
        try:
            img = cv2.imread(path)
            if img is None:
                print("    ❌ fail to load pic")
                continue
            
            stats['total_processed'] += 1
            
            
            keypoints, descriptors, used_mask, mask, method_used = \
                extractor.extract_features_with_mask_focus(img, path, mask_folder)
            
            
            if method_used not in stats['methods_used']:
                stats['methods_used'][method_used] = 0
            stats['methods_used'][method_used] += 1
            
            # check features quality
            if len(keypoints) < 8:
                print(f"    ❌ not enough interest point ({len(keypoints)}个)，jump")
                continue
            
            feature_data = {
                'filename': os.path.basename(path),
                'image_path': path,
                'keypoints_count': len(keypoints),
                'descriptors': descriptors,
                'keypoints': [(kp.pt, kp.size, kp.angle, kp.response, kp.octave) 
                            for kp in keypoints],
                'used_mask': used_mask,
                'mask_available': mask is not None,
                'extraction_method': method_used,
                'image_shape': img.shape
            }
            
            all_features.append(feature_data)
            stats['successful'] += 1
            if used_mask:
                stats['with_mask'] += 1
            
            # visualised the first few cases
            if stats['successful'] <= 2:
                visualize_focused_result(img, keypoints, mask, os.path.basename(path), method_used)
            
        except Exception as e:
            print(f"    ❌ error: {e}")
            continue
        
        # 定期清理内存
        if i % 10 == 0:
            gc.collect()
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("process statistic:")
    print(f"   total pic: {len(image_paths)}")
    print(f"   success: {stats['successful']}")
    print(f"   mask: {stats['with_mask']}")
    print(f"   success rate: {stats['successful']/len(image_paths)*100:.1f}%")
    print("   methods:")
    for method, count in stats['methods_used'].items():
        print(f"     - {method}: {count}pic")
    
    return all_features, image_paths, stats

def visualize_focused_result(image, keypoints, mask, filename, method_used):
    """focus on target features"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 原始图像
    axes[0,0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0,0].set_title(f'原始图像: {filename}')
    axes[0,0].axis('off')
    
    # Mask可视化
    if mask is not None:
        # 显示mask叠加在原始图像上
        masked_rgb = image.copy()
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = [0, 255, 0]  # 绿色mask
        overlay = cv2.addWeighted(masked_rgb, 0.7, colored_mask, 0.3, 0)
        axes[0,1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[0,1].set_title(f'Mask覆盖 (绿色区域)')
    else:
        axes[0,1].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0,1].set_title('无Mask')
    axes[0,1].axis('off')
    
    # 特征点分布
    kp_img = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0), 
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[1,0].imshow(cv2.cvtColor(kp_img, cv2.COLOR_BGR2RGB))
    axes[1,0].set_title(f'特征点分布: {len(keypoints)}个\n方法: {method_used}')
    axes[1,0].axis('off')
    
    # 特征点响应值分布
    if keypoints:
        responses = [kp.response for kp in keypoints]
        axes[1,1].hist(responses, bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[1,1].set_xlabel('特征点响应值')
        axes[1,1].set_ylabel('数量')
        axes[1,1].set_title('特征点响应值分布')
        axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    image_folder = "/home/blake/Desktop/Sensing_CW/CW_Pic"
    mask_folder = "/home/blake/Desktop/Sensing_CW/CW_Pic/masks"
    
    print("🎯 目标物体特征提取")
    print("=" * 50)
    print("本次修复重点:")
    print("  • 简化预处理，避免破坏目标物体纹理")
    print("  • 增强mask应用调试信息")
    print("  • 多种特征提取策略备用")
    print("  • 详细的处理统计")
    print("=" * 50)
    
    if not os.path.exists(image_folder):
        print(f"❌ 图像文件夹不存在: {image_folder}")
        return
    
    # 选择特征提取方法
    method_choice = input("选择特征提取方法 (1=ORB, 2=SIFT): ").strip()
    method = 'SIFT' if method_choice == '2' else 'ORB'
    
    print(f"\n开始处理，使用 {method} 方法...")
    
    # 处理图像
    features, image_paths, stats = process_images_focused(
        image_folder, mask_folder, batch_size=10, method=method
    )
    
    if features:
        print(f"\n✅ 成功提取 {len(features)} 张图像的特征")
        
        # 保存结果
        save_choice = input("\n是否保存特征数据？(y/n): ").lower()
        if save_choice == 'y':
            import pickle
            from datetime import datetime
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f'features.pkl'
            
            save_data = {
                'features': features,
                'image_paths': image_paths,
                'stats': stats,
                'method': method,
                'timestamp': timestamp,
                'description': '专注于目标物体的特征提取'
            }
            
            with open(output_file, 'wb') as f:
                pickle.dump(save_data, f)
            print(f"✅ 特征数据已保存到: {output_file}")
    else:
        print("❌ 没有成功提取任何特征")
    
    print("\n处理完成!")

if __name__ == "__main__":
    main()
