#!/usr/bin/env python3
"""
Grasp Execution Node for MoveIt Demo
Touch demonstration without gripper - sequentially touch all grasp points
"""

import time
import rclpy
from rclpy.node import Node
from rclpy.logging import get_logger
from geometry_msgs.msg import PoseArray, PoseStamped
from visualization_msgs.msg import MarkerArray
from moveit.planning import MoveItPy, PlanRequestParameters
from moveit.core.robot_state import RobotState
from moveit.core.kinematic_constraints import construct_joint_constraint


class GraspExecutionNode(Node):
    def __init__(self):
        super().__init__('grasp_execution_node')
        
        # Initialize MoveItPy
        self.robot = MoveItPy(node_name="grasp_execution_node")
        self.planning_component = self.robot.get_planning_component("ur_manipulator")
        self.logger = self.get_logger()
        
        # Subscribers
        self.grasp_pose_sub = self.create_subscription(
            PoseArray,
            '/grasping_poses',
            self.grasp_pose_callback,
            10
        )
        
        self.marker_sub = self.create_subscription(
            MarkerArray,
            '/visualization_marker_array',
            self.marker_callback,
            10
        )
        
        # State variables
        self.current_grasp_poses = []
        self.execution_in_progress = False
        
        # Parameters
        self.touch_duration = 0.2  # Seconds to stay at each touch point
        self.pre_touch_offset = 0.05  # 5cm above target for approach
        
        self.logger.info("🤖 Touch Demonstration Node initialized - No gripper required")

    def marker_callback(self, msg):
        """Process visualization markers"""
        if msg.markers:
            self.logger.info(f"📊 Received {len(msg.markers)} visualization markers")

    def grasp_pose_callback(self, msg):
        """Process incoming grasp poses"""
        if self.execution_in_progress:
            self.logger.warning("🚫 Execution in progress, ignoring new grasp poses")
            return
            
        self.current_grasp_poses = msg.poses
        self.logger.info(f"🎯 Received {len(self.current_grasp_poses)} touch points")
        
        if self.current_grasp_poses:
            self.execute_touch_sequence()

    def plan_and_execute(self, planning_component, vel=0.1, accel=0.1, description=""):
        """Helper function to plan and execute motion with detailed logging"""
        try:
            params = PlanRequestParameters(self.robot)
        except TypeError:
            params = PlanRequestParameters(self.robot, "ur_manipulator")
        
        params.planning_pipeline = "ompl"
        params.planner_id = "RRTConnectkConfigDefault"
        params.max_velocity_scaling_factor = vel
        params.max_acceleration_scaling_factor = accel

        self.logger.info(f"📐 Planning {description}...")
        plan_result = planning_component.plan(params)

        if plan_result:
            self.logger.info(f"⚡ Executing {description}...")
            robot_trajectory = plan_result.trajectory
            execution_status = self.robot.execute(robot_trajectory, controllers=[])
            self.logger.info(f"✅ {description} completed")
            time.sleep(0.5)  # Short pause after execution
            return True
        else:
            self.logger.error(f"❌ {description} planning failed")
            return False

    def move_to_pre_touch_pose(self, target_pose, point_id):
        """Move to a pre-touch position (slightly above the target)"""
        pre_touch_pose = PoseStamped()
        pre_touch_pose.header.frame_id = "base_link"
        pre_touch_pose.pose = target_pose
        pre_touch_pose.pose.position.z += self.pre_touch_offset
        
        self.planning_component.set_start_state_to_current_state()
        self.planning_component.set_goal_state(
            pose_stamped_msg=pre_touch_pose, 
            pose_link="tool0"
        )
        
        return self.plan_and_execute(
            self.planning_component, 
            vel=0.15, 
            accel=0.15,
            description=f"approach to point {point_id + 1}"
        )

    def move_to_touch_pose(self, target_pose, point_id):
        """Move to the actual touch pose"""
        touch_pose = PoseStamped()
        touch_pose.header.frame_id = "base_link"
        touch_pose.pose = target_pose
        
        self.planning_component.set_start_state_to_current_state()
        self.planning_component.set_goal_state(
            pose_stamped_msg=touch_pose, 
            pose_link="tool0"
        )
        
        return self.plan_and_execute(
            self.planning_component, 
            vel=0.1, 
            accel=0.1,
            description=f"touch movement to point {point_id + 1}"
        )

    def return_to_home(self):
        """Return to home position"""
        self.planning_component.set_start_state_to_current_state()
        self.planning_component.set_goal_state(configuration_name="home")
        
        return self.plan_and_execute(
            self.planning_component, 
            vel=0.2, 
            accel=0.2,
            description="return to home"
        )

    def execute_single_touch(self, point_id, touch_pose):
        """Execute single touch sequence for one point"""
        self.logger.info(f"🔄 Processing touch point {point_id + 1}/{len(self.current_grasp_poses)}")
        
        try:
            # Step 1: Move to pre-touch position
            if not self.move_to_pre_touch_pose(touch_pose, point_id):
                self.logger.warning(f"❌ Approach failed for point {point_id + 1}")
                return False
            
            # Step 2: Move to actual touch position
            if not self.move_to_touch_pose(touch_pose, point_id):
                self.logger.warning(f"❌ Touch movement failed for point {point_id + 1}")
                return False
            
            # Step 3: Stay at touch position for demonstration
            self.logger.info(f"⏱️  Staying at point {point_id + 1} for {self.touch_duration}s")
            time.sleep(self.touch_duration)
            
            # Step 4: Return to pre-touch position
            if not self.move_to_pre_touch_pose(touch_pose, point_id):
                self.logger.warning(f"❌ Retreat failed for point {point_id + 1}")
                return False
            
            self.logger.info(f"✅ Touch point {point_id + 1} completed successfully!")
            return True
            
        except Exception as e:
            self.logger.error(f"💥 Exception during touch point {point_id + 1}: {str(e)}")
            return False

    def execute_touch_sequence(self):
        """Execute complete touch sequence for all points"""
        if not self.current_grasp_poses:
            self.logger.warning("⚠️ No touch points available")
            return
        
        self.execution_in_progress = True
        
        self.logger.info("🚀 Starting sequential touch demonstration...")
        self.logger.info(f"📍 Will touch {len(self.current_grasp_poses)} points in sequence")
        
        # Start from home position
        self.logger.info("🏠 Starting from home position...")
        self.return_to_home()
        
        # Sequentially touch all points
        successful_touches = 0
        
        for point_id, touch_pose in enumerate(self.current_grasp_poses):
            self.logger.info(f"🎯 [{point_id + 1}/{len(self.current_grasp_poses)}] Targeting touch point")
            
            if self.execute_single_touch(point_id, touch_pose):
                successful_touches += 1
                self.logger.info(f"📊 Progress: {successful_touches}/{len(self.current_grasp_poses)} points touched")
                
                # Return to home between points (except after the last one)
                if point_id < len(self.current_grasp_poses) - 1:
                    self.logger.info("🏠 Returning to home before next point...")
                    self.return_to_home()
            else:
                self.logger.warning(f"⚠️ Skipping point {point_id + 1} due to failure")
                # Still return to home before trying next point
                if point_id < len(self.current_grasp_poses) - 1:
                    self.return_to_home()
        
        # Final return to home after completing all points
        self.logger.info("🏠 All points processed, returning to final home position")
        self.return_to_home()
        
        self.execution_in_progress = False
        self.logger.info(f"🎊 Touch demonstration completed! Successfully touched {successful_touches}/{len(self.current_grasp_poses)} points")


def main():
    rclpy.init()
    node = GraspExecutionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.logger.info("👋 Shutting down Touch Demonstration Node")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
