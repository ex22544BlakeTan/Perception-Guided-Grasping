#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_pose
import threading
import time

class GraspExecutor(Node):
    def __init__(self):
        super().__init__('grasp_executor')
        
        # TF2相关
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 订阅抓取位姿
        self.grasp_sub = self.create_subscription(
            PoseArray,
            '/grasping_poses', 
            self.grasp_callback,
            10
        )
        
        # MoveIt相关（延迟初始化）
        self.moveit_initialized = False
        self.robot = None
        self.arm = None
        
        # 状态管理
        self.lock = threading.Lock()
        self.current_grasp_poses = []
        self.new_grasp_data_received = False
        self.execution_in_progress = False
        
        # 定时器：延迟初始化MoveIt
        self.init_timer = self.create_timer(2.0, self.initialize_moveit)
        
        # 执行定时器：定期检查新抓取点
        self.execution_timer = self.create_timer(3.0, self.check_and_execute)
        
        self.get_logger().info("🤖 抓取执行器节点已启动，等待抓取点和MoveIt初始化...")
    
    def initialize_moveit(self):
        """延迟初始化MoveIt，确保ROS2环境就绪"""
        if self.moveit_initialized:
            return
            
        try:
            from moveit.planning import MoveItPy
            
            self.get_logger().info("正在初始化MoveItPy...")
            self.robot = MoveItPy(node_name="grasp_executor")
            self.arm = self.robot.get_planning_component("ur_manipulator")
            self.moveit_initialized = True
            
            self.get_logger().info("✅ MoveItPy初始化成功")
            
        except ImportError as e:
            self.get_logger().error(f"无法导入MoveItPy: {e}")
        except Exception as e:
            self.get_logger().warning(f"MoveItPy初始化失败，重试中...: {e}")
    
    def grasp_callback(self, msg):
        """收到抓取位姿后的处理"""
        if not msg.poses:
            self.get_logger().warning("收到空的抓取位姿列表")
            return
            
        with self.lock:
            self.current_grasp_poses = msg.poses
            self.new_grasp_data_received = True
            
        self.get_logger().info(f"✅ 收到 {len(msg.poses)} 个抓取位姿，准备执行")
        
        # 打印抓取点信息用于调试
        for i, pose in enumerate(msg.poses):
            self.get_logger().info(f"  抓取点 {i+1}: 位置({pose.position.x:.3f}, {pose.position.y:.3f}, {pose.position.z:.3f})")
    
    def check_and_execute(self):
        """检查并执行抓取序列"""
        if not self.moveit_initialized:
            self.get_logger().warning("MoveIt未初始化，等待中...")
            return
            
        if self.execution_in_progress:
            self.get_logger().info("执行正在进行中，跳过...")
            return
            
        with self.lock:
            if not self.new_grasp_data_received or not self.current_grasp_poses:
                return
            self.new_grasp_data_received = False
            grasp_poses = self.current_grasp_poses.copy()
        
        # 在新线程中执行抓取序列
        self.execution_in_progress = True
        execution_thread = threading.Thread(
            target=self.execute_grasp_sequence, 
            args=(grasp_poses,)
        )
        execution_thread.daemon = True
        execution_thread.start()
    
    def execute_grasp_sequence(self, grasp_poses):
        """执行完整的抓取序列"""
        self.get_logger().info("🚀 开始执行抓取序列...")
        
        try:
            # 0. 首先回到home位置
            if not self.move_to_home():
                self.get_logger().error("无法回到home位置，中止执行")
                self.execution_in_progress = False
                return
            
            # 1. 对每个抓取位姿执行抓取
            for i, grasp_pose_world in enumerate(grasp_poses):
                self.get_logger().info(f"=== 执行抓取 #{i+1}/{len(grasp_poses)} ===")
                
                # 转换坐标系
                grasp_pose_base = self.transform_pose_to_base_link(grasp_pose_world)
                if grasp_pose_base is None:
                    self.get_logger().error(f"抓取位姿 #{i+1} 坐标变换失败，跳过")
                    continue
                
                success = self.execute_single_grasp(grasp_pose_base, i)
                
                if not success:
                    self.get_logger().warning(f"抓取 #{i+1} 失败，继续下一个")
                    # 回到安全位置再继续
                    self.move_to_home()
                
                # 短暂暂停
                time.sleep(1)
            
            # 最终回到home位置
            self.move_to_home()
            self.get_logger().info("🎉 抓取序列完成!")
            
        except Exception as e:
            self.get_logger().error(f"抓取序列执行失败: {e}")
        finally:
            self.execution_in_progress = False
    
    def transform_pose_to_base_link(self, pose_world):
        """将位姿从world坐标系转换到base_link坐标系"""
        try:
            # 等待坐标变换可用
            transform = self.tf_buffer.lookup_transform(
                'base_link', 'world', rclpy.time.Time()
            )
            
            # 转换位姿
            pose_stamped = PoseStamped()
            pose_stamped.pose = pose_world
            pose_stamped.header.frame_id = 'world'
            pose_stamped.header.stamp = self.get_clock().now().to_msg()
            
            pose_base_link = do_transform_pose(pose_stamped.pose, transform)
            
            self.get_logger().info(f"坐标变换成功: world -> base_link")
            self.get_logger().info(f"  原始位置: ({pose_world.position.x:.3f}, {pose_world.position.y:.3f}, {pose_world.position.z:.3f})")
            self.get_logger().info(f"  变换后位置: ({pose_base_link.position.x:.3f}, {pose_base_link.position.y:.3f}, {pose_base_link.position.z:.3f})")
            
            return pose_base_link
            
        except Exception as e:
            self.get_logger().error(f"坐标变换失败: {e}")
            return None
    
    def execute_single_grasp(self, grasp_pose_base, grasp_id):
        """执行单个抓取动作"""
        try:
            from geometry_msgs.msg import PoseStamped
            
            self.get_logger().info(f"执行抓取动作 #{grasp_id+1}")
            
            # 1. 移动到接近位置
            self.get_logger().info("步骤1: 移动到接近位置")
            approach_pose = self.create_approach_pose(grasp_pose_base)
            if not self.move_to_cartesian_pose(approach_pose):
                return False
            
            # 2. 移动到抓取位置
            self.get_logger().info("步骤2: 移动到抓取位置") 
            grasp_pose_stamped = PoseStamped()
            grasp_pose_stamped.pose = grasp_pose_base
            grasp_pose_stamped.header.frame_id = "base_link"
            if not self.move_to_cartesian_pose(grasp_pose_stamped):
                return False
            
            # 3. 模拟抓取动作
            self.get_logger().info("步骤3: 执行抓取动作")
            self.perform_grasp_action()
            
            # 4. 抬升物体
            self.get_logger().info("步骤4: 抬升物体")
            lift_pose = self.create_lift_pose(grasp_pose_base)
            if not self.move_to_cartesian_pose(lift_pose):
                return False
            
            # 5. 移动到放置位置
            self.get_logger().info("步骤5: 移动到放置位置")
            place_pose = self.create_place_pose()
            if not self.move_to_cartesian_pose(place_pose):
                return False
            
            # 6. 模拟放置动作
            self.get_logger().info("步骤6: 执行放置动作")
            self.perform_release_action()
            
            self.get_logger().info(f"✅ 抓取 #{grasp_id+1} 完成")
            return True
            
        except Exception as e:
            self.get_logger().error(f"抓取 #{grasp_id+1} 失败: {e}")
            return False
    
    def create_approach_pose(self, grasp_pose):
        """创建接近位置（抓取位置上方）"""
        from geometry_msgs.msg import PoseStamped
        
        approach_pose = PoseStamped()
        approach_pose.header.frame_id = "base_link"
        approach_pose.pose = grasp_pose
        approach_pose.pose.position.z += 0.1  # 在抓取位置上方10cm
        return approach_pose
    
    def create_lift_pose(self, grasp_pose):
        """创建抬升位置"""
        from geometry_msgs.msg import PoseStamped
        
        lift_pose = PoseStamped() 
        lift_pose.header.frame_id = "base_link"
        lift_pose.pose = grasp_pose
        lift_pose.pose.position.z += 0.15  # 抬升15cm
        return lift_pose
    
    def create_place_pose(self):
        """创建放置位置"""
        from geometry_msgs.msg import PoseStamped
        
        place_pose = PoseStamped()
        place_pose.header.frame_id = "base_link"
        place_pose.pose.position.x = 0.3
        place_pose.pose.position.y = 0.3
        place_pose.pose.position.z = 0.3
        place_pose.pose.orientation.x = 0.0
        place_pose.pose.orientation.y = 0.707
        place_pose.pose.orientation.z = 0.0
        place_pose.pose.orientation.w = 0.707
        return place_pose
    
    def move_to_cartesian_pose(self, pose_stamped):
        """移动到笛卡尔空间位姿"""
        try:
            from moveit.planning import PlanRequestParameters
            
            self.arm.set_start_state_to_current_state()
            self.arm.set_goal_state(pose_stamped_msg=pose_stamped, pose_link="tool0")
            
            params = PlanRequestParameters(self.robot)
            params.planning_pipeline = "ompl"
            params.planner_id = "RRTConnectkConfigDefault"
            params.max_velocity_scaling_factor = 0.1
            params.max_acceleration_scaling_factor = 0.1
            
            self.get_logger().info(f"规划到位置: ({pose_stamped.pose.position.x:.3f}, {pose_stamped.pose.position.y:.3f}, {pose_stamped.pose.position.z:.3f})")
            
            plan_result = self.arm.plan(params)
            
            if plan_result:
                self.get_logger().info("✅ 规划成功，开始执行")
                self.robot.execute(plan_result.trajectory, controllers=[])
                time.sleep(1)  # 等待执行完成
                return True
            else:
                self.get_logger().warning("❌ 运动规划失败")
                return False
                
        except Exception as e:
            self.get_logger().error(f"运动执行错误: {e}")
            return False
    
    def move_to_home(self):
        """移动到home位置"""
        try:
            from moveit.planning import PlanRequestParameters
            
            self.arm.set_start_state_to_current_state()
            self.arm.set_goal_state(configuration_name="home")
            
            params = PlanRequestParameters(self.robot)
            params.planning_pipeline = "ompl"
            params.planner_id = "RRTConnectkConfigDefault"
            params.max_velocity_scaling_factor = 0.2
            params.max_acceleration_scaling_factor = 0.2
            
            self.get_logger().info("规划回到home位置...")
            
            plan_result = self.arm.plan(params)
            
            if plan_result:
                self.get_logger().info("✅ 回到home位置规划成功")
                self.robot.execute(plan_result.trajectory, controllers=[])
                time.sleep(1)
                return True
            else:
                self.get_logger().warning("❌ 回到home位置失败")
                return False
                
        except Exception as e:
            self.get_logger().error(f"回到home位置错误: {e}")
            return False
    
    def perform_grasp_action(self):
        """模拟夹爪闭合动作"""
        self.get_logger().info("🤏 夹爪闭合")
        time.sleep(1)
    
    def perform_release_action(self):
        """模拟夹爪打开动作""" 
        self.get_logger().info("🖐️ 夹爪打开")
        time.sleep(1)

def main():
    rclpy.init()
    node = GraspExecutor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("抓取执行器节点关闭")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
