# Perception-Guided Grasping

**Structure-from-Motion 3D reconstruction → grasp detection → MoveIt 2 execution on a UR5e.**

An end-to-end perception-to-manipulation pipeline: reconstruct a 3D point cloud of a cluttered tabletop from multiple RGB images using classical Structure-from-Motion, detect feasible grasp poses on the reconstructed cloud, and execute them on a UR5e manipulator via ROS 2 + MoveIt 2.

> Developed for the Sensing & Perception module, MSc Robotics, King's College London. Test objects from the YCB dataset.

## Pipeline

```
RGB images (+ object masks)
  → Feature extraction      (ORB / SIFT, mask-guided, CLAHE)
  → Feature matching        (BF / FLANN, Lowe's ratio 0.75)
  → Camera pose             (Fundamental → Essential → recoverPose, RANSAC)
  → Triangulation           (colored 3D point cloud, .ply)
  ── ROS 2 ──────────────────────────────────────────────
  → Point-cloud publisher   (PointCloud2)
  → Grasp detection         (normals / curvature, multi-strategy candidates, quality scoring)
  → Grasp execution         (MoveIt 2 / MoveItPy, OMPL RRT-Connect, approach–touch–retract)
```

## Modules & key techniques

**1. Feature extraction** — `src/feature_extraction.py`
Mask-guided ORB / SIFT targeting YCB objects, with CLAHE contrast enhancement inside the mask. A 3-tier fallback (in-mask → full-image + mask filter → relaxed full-image) guarantees enough features; response-ranked, up to 800 keypoints per image.

**2. Feature matching** — `src/feature_matching.py`
BFMatcher (Hamming / L2) or FLANN (KD-tree); Lowe's ratio test (0.75) and a ≥15-match threshold to reject weak pairs; results serialized for downstream stages.

**3. Camera pose estimation** — `src/camera_pose.py`
Three-stage geometric verification: Fundamental matrix (RANSAC) → Essential matrix (with intrinsics) → `recoverPose` (R, t), with inlier-count gates (≥8 / ≥10) for a metric two-view reconstruction.

**4. Triangulation** — `src/triangulation.py`
`cv2.triangulatePoints` with multi-constraint filtering (depth / range / distance); produces a colored, normalized point cloud exported as `.ply`, with optional Open3D visualization.

**5. Point-cloud processor (ROS 2)** — `src/ros_src/sensingcw/sensingcw/pointcloud_processor.py`
Parses `.ply` and publishes a ROS 2 `PointCloud2` on `/reconstructed_pointcloud`; auto path search across workspace layouts; synthetic fallback cloud when data is missing.

**6. Grasp detection (ROS 2)** — `src/ros_src/sensingcw/sensingcw/grasping_detector.py`
PCA-based normals + curvature → curvature segmentation → multi-strategy grasp candidates (flat-surface / PCA side & top / prominent-point). Quality score = `0.3·reachability + 0.4·stability + 0.3·type`; publishes `/grasping_poses` (PoseArray) and RViz markers (color-coded by score).

**7. Grasp execution (ROS 2 + MoveIt 2)** — `src/ros_src/moveit_demo/moveit_demo/grasp_execution_node.py`
`MoveItPy` on a UR5e; OMPL RRT-Connect planning; a three-stage **approach → touch → retract** strategy with velocity/acceleration scaling; sequential multi-point demonstration with per-point error recovery (a single failed point does not abort the sequence).

## Tech stack
Python · OpenCV · Open3D · NumPy · ROS 2 (Humble) · MoveIt 2 (MoveItPy) · RViz · UR5e

## Repository layout
```
src/
  feature_extraction.py        # SfM: keypoints
  feature_matching.py          # SfM: matching
  camera_pose.py               # SfM: relative pose (Essential matrix)
  triangulation.py             # SfM: 3D reconstruction → .ply
  ros_src/
    sensingcw/                 # ROS 2: point-cloud publisher + grasp detection
    moveit_demo/               # ROS 2: MoveIt 2 grasp execution (UR5e)
```
## Scope & limitations
This is a classical, feature-based Structure-from-Motion pipeline built as a
coursework, not a production system. Reconstruction is **sparse** and sensitive
to viewpoint, texture and the small number of input views, so absolute metric
accuracy is limited. The focus is the **end-to-end flow** — perception → grasp
reasoning → ROS 2 / MoveIt 2 execution — and the systems integration, rather than
reconstruction quality. Dense or learned reconstruction (MVS, or an RGB-D sensor)
would be the natural next step for production use.


## Notes
- Input RGB images / object masks (YCB) and generated outputs (`.ply`, `.pkl`, visualizations) are **not** committed — point the scripts at your own data directory.
- This repository contains source only; ROS 2 `build/`, `install/` and `log/` artifacts are excluded.


