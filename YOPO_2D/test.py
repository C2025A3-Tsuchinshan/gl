"""
2D YOPO 测试和可视化
"""

import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arrow
from matplotlib.collections import LineCollection
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import cfg
from simulator.map_generator import Map2D
from simulator.sensor import Lidar2D
from simulator.dynamics import Robot2D, Poly5Solver2D
from policy.network import YopoNetwork2D
from policy.primitive import LatticePrimitive2D


class YopoSimulator2D:
    """2D YOPO仿真器"""
    
    def __init__(
        self,
        model_path: str = None,
        use_gpu: bool = True
    ):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # 加载网络
        self.network = YopoNetwork2D().to(self.device)
        if model_path and os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.network.load_state_dict(state_dict)
            print(f"Loaded model from {model_path}")
        else:
            print("Warning: Using untrained model!")
        self.network.eval()
        
        # 组件
        self.map_2d = None
        self.robot = Robot2D()
        self.lidar = Lidar2D()
        self.primitives = LatticePrimitive2D.get_instance()
        
        # 参数
        sim_cfg = cfg['simulation']
        self.dt = sim_cfg['dt']
        self.max_steps = sim_cfg['max_steps']
        self.goal_threshold = sim_cfg['goal_threshold']
        # 碰撞恢复相关参数
        self.max_collision_attempts = sim_cfg.get('max_collision_attempts', 3)  # 最大恢复尝试次数
        
        # 状态
        self.goal = None
        self.trajectory = []
        self.current_traj_poly = None
        self.traj_start_time = 0.0
    
    def reset(
        self,
        map_type: str = None,
        start_pos: np.ndarray = None,
        goal_pos: np.ndarray = None,
        seed: int = None
    ):
        """重置仿真"""
        # 生成地图
        seed = seed or np.random.randint(0, 10000)
        self.map_2d = Map2D(seed=seed)
        self.map_2d.generate(map_type)
        
        # 设置起点
        if start_pos is None:
            start_pos = self.map_2d.sample_free_position(self.robot.radius)
        
        # 设置终点
        if goal_pos is None:
            for _ in range(100):
                goal_pos = self.map_2d.sample_free_position(self.robot.radius)
                if goal_pos is not None and np.linalg.norm(goal_pos - start_pos) > 10:
                    break
        
        self.goal = goal_pos
        
        # 重置机器人
        heading = np.arctan2(goal_pos[1] - start_pos[1], goal_pos[0] - start_pos[0])
        self.robot.reset(
            position=start_pos,
            velocity=np.array([0.5, 0.0]),  # 初始速度
            heading=heading
        )
        
        # 清空轨迹
        self.trajectory = [start_pos.copy()]
        self.current_traj_poly = None
        # 重置碰撞相关状态
        self.collision_count = 0
        self.last_collision_pos = None

        return self.get_observation()
    
    def get_observation(self) -> dict:
        """获取观测"""
        state = self.robot.get_state()
        
        # 激光扫描
        lidar_scan = self.lidar.scan(
            self.map_2d, state['position'], state['heading'], add_noise=False
        )
        lidar_normalized = self.lidar.normalize_ranges(lidar_scan)
        
        # 机体状态
        state_body = self.robot.get_body_state(self.goal)
        
        return {
            'lidar': lidar_normalized,
            'lidar_raw': lidar_scan,
            'state_body': state_body,
            'position': state['position'],
            'velocity': state['velocity'],
            'heading': state['heading'],
            'goal': self.goal
        }
    
    @torch.no_grad()
    def plan(self, obs: dict) -> dict:
        """规划轨迹，并对所有候选进行碰撞检测过滤"""
        # 准备输入
        lidar = torch.tensor(obs['lidar'], dtype=torch.float32, device=self.device).unsqueeze(0)
        state = torch.tensor(obs['state_body'], dtype=torch.float32, device=self.device).unsqueeze(0)
        
        # 网络推理
        endstate, score = self.network.inference(lidar, state)
        # endstate: [1, N, 6], score: [1, N]
        endstate_np = endstate[0].cpu().numpy()
        scores_np = score[0].cpu().numpy()
        num_candidates = endstate_np.shape[0]

        # 转到世界坐标系并对每条候选轨迹做碰撞检测
        heading = obs['heading']
        position = obs['position']
        c, s = np.cos(heading), np.sin(heading)
        R = np.array([[c, -s], [s, c]])

        safe_flags = np.ones(num_candidates, dtype=bool)
        collision_check_points = cfg['trajectory'].get('collision_check_points', 20)
        margin = self.robot.radius + cfg['trajectory'].get('robot_inflation', 0.0)

        for i in range(num_candidates):
            e = endstate_np[i]
            end_pos_body = e[:2]
            end_vel_body = e[2:4]
            end_acc_body = e[4:6]

            end_pos_world = R @ end_pos_body + position
            end_vel_world = R @ end_vel_body
            end_acc_world = R @ end_acc_body

            # 构建多项式轨迹
            traj_poly = Poly5Solver2D(
                pos0=position,
                vel0=obs['velocity'],
                acc0=np.zeros(2),
                pos1=end_pos_world,
                vel1=end_vel_world,
                acc1=end_acc_world,
                T=self.primitives.segment_time
            )

            # 采样检查碰撞
            t_vals = np.linspace(0, self.primitives.segment_time, num=collision_check_points)
            positions = np.array([traj_poly.get_position(t) for t in t_vals])  # [K, 2]

            # 若任一采样点无效（与障碍物接触），则认为该候选不安全
            for p in positions:
                if not self.map_2d.is_valid_position(p, margin):
                    safe_flags[i] = False
                    break

        # 对不安全候选施加惩罚，使其不被选中；如果没有安全候选，则回退到最小score（fallback）
        penalized_scores = scores_np.copy()
        penalized_scores[~safe_flags] += 1e6

        chosen_idx = int(np.argmin(penalized_scores))
        no_safe = not np.any(safe_flags)

        # 构建最终选择的轨迹
        chosen_end = endstate_np[chosen_idx]
        end_pos_body = chosen_end[:2]
        end_vel_body = chosen_end[2:4]
        end_acc_body = chosen_end[4:6]
        end_pos_world = R @ end_pos_body + position
        end_vel_world = R @ end_vel_body
        end_acc_world = R @ end_acc_body

        traj_poly = Poly5Solver2D(
            pos0=position,
            vel0=obs['velocity'],
            acc0=np.zeros(2),
            pos1=end_pos_world,
            vel1=end_vel_world,
            acc1=end_acc_world,
            T=self.primitives.segment_time
        )

        return {
            'trajectory': traj_poly,
            'end_pos': end_pos_world,
            'end_vel': end_vel_world,
            'score': scores_np,
            'best_idx': chosen_idx,
            'all_endstates': endstate_np,
            'safe_flags': safe_flags,
            'no_safe': no_safe
        }
    
    def step(self, plan_result: dict = None) -> tuple:
        """执行一步仿真"""
        # 如果没有轨迹或需要重新规划
        if plan_result is not None:
            self.current_traj_poly = plan_result['trajectory']
            self.traj_start_time = 0.0
        
        if self.current_traj_poly is None:
            obs = self.get_observation()
            plan_result = self.plan(obs)
            self.current_traj_poly = plan_result['trajectory']
            self.traj_start_time = 0.0
        
        # 从轨迹获取控制命令
        t = self.traj_start_time + self.dt
        if t > self.primitives.segment_time:
            # 轨迹结束，重新规划
            obs = self.get_observation()
            plan_result = self.plan(obs)
            self.current_traj_poly = plan_result['trajectory']
            self.traj_start_time = 0.0
            t = self.dt
        
        pos_cmd = self.current_traj_poly.get_position(t)
        vel_cmd = self.current_traj_poly.get_velocity(t)
        acc_cmd = self.current_traj_poly.get_acceleration(t)
        
        # 执行控制
        self.robot.step_with_control(pos_cmd, vel_cmd, acc_cmd, self.dt)
        
        self.traj_start_time = t
        self.trajectory.append(self.robot.position.copy())
        
        # 检查终止条件
        dist_to_goal = np.linalg.norm(self.robot.position - self.goal)
        reached_goal = dist_to_goal < self.goal_threshold
        collision = not self.map_2d.is_valid_position(self.robot.position, self.robot.radius)
        
        # 构建 info
        info = {
            'dist_to_goal': dist_to_goal,
            'collision': collision,
            'success': reached_goal and not collision
        }
        
        done = reached_goal and not collision

        if collision:
            # 增加计数并记录碰撞位置
            self.collision_count = getattr(self, 'collision_count', 0) + 1
            self.last_collision_pos = self.robot.position.copy()

            # 回退到上一个安全历史点（如果有）并裁剪轨迹
            last_safe_pos = None
            for idx in range(len(self.trajectory) - 1, -1, -1):
                if self.map_2d.is_valid_position(self.trajectory[idx], self.robot.radius):
                    last_safe_pos = self.trajectory[idx]
                    self.trajectory = self.trajectory[:idx+1]
                    break
            if last_safe_pos is None:
                last_safe_pos = self.trajectory[0]

            # 回退机器人并准备重新规划
            self.robot.position = last_safe_pos.copy()
            self.robot.velocity = np.zeros_like(self.robot.velocity)
            self.current_traj_poly = None
            self.traj_start_time = 0.0

            # 判断是否超过允许恢复次数
            if self.collision_count >= self.max_collision_attempts:
                done = True
                info['failure_reason'] = 'collision_limit'
                info['success'] = False
            else:
                info['recovery'] = True
                info['success'] = False
        else:
            # 正常步进，清除恢复状态
            self.collision_count = 0
            self.last_collision_pos = None

        return self.get_observation(), done, info
    
    def run_episode(self, max_steps: int = None, visualize: bool = True) -> dict:
        """运行一个episode"""
        max_steps = max_steps or self.max_steps
        
        obs = self.get_observation()
        
        if visualize:
            fig, axes = self.setup_visualization()
            plt.show(block=False)  # 非阻塞显示窗口
        
        for step in range(max_steps):
            # 规划
            plan_result = self.plan(obs)
            
            # 可视化（局部+全局）
            if visualize:
                self.update_visualization(axes, obs, plan_result)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.001)
            
            # 执行
            obs, done, info = self.step(plan_result)

            # 如果触发了碰撞恢复，打印信息（便于调试）
            if info.get('recovery', False):
                print(f"Collision detected. Recovery attempt {self.collision_count}/{self.max_collision_attempts}. Rolling back to safe point.")

            if done:
                break
        
        if visualize:
            plt.ioff()
            plt.close(fig)  # 关闭窗口以避免阻塞
        
        return {
            'trajectory': np.array(self.trajectory),
            'success': info.get('success', False),
            'steps': step + 1,
            'final_dist': info['dist_to_goal']
        }
    
    def setup_visualization(self):
        """设置可视化（左：局部视图，右：全局视图）"""
        fig, (ax_local, ax_global) = plt.subplots(1, 2, figsize=(16, 8))
        ax_local.set_aspect('equal')
        ax_global.set_aspect('equal')
        ax_global.set_title('Global view')
        ax_global.set_xlim(0, self.map_2d.size[0])
        ax_global.set_ylim(0, self.map_2d.size[1])
        return fig, (ax_local, ax_global)
    
    def update_visualization(self, axes, obs: dict, plan_result: dict):
        """更新可视化（axes: (ax_local, ax_global))"""
        ax, ax_global = axes
        ax.clear()
        ax_global.clear()
        
        # 绘制地图
        ax.imshow(
            self.map_2d.grid.T, origin='lower', cmap='binary',
            extent=[0, self.map_2d.size[0], 0, self.map_2d.size[1]],
            alpha=0.5
        )
        ax_global.imshow(
            self.map_2d.grid.T, origin='lower', cmap='binary',
            extent=[0, self.map_2d.size[0], 0, self.map_2d.size[1]],
            alpha=0.3
        )
        
        # 绘制目标
        ax.plot(self.goal[0], self.goal[1], 'g*', markersize=20, label='Goal')
        ax_global.plot(self.goal[0], self.goal[1], 'g*', markersize=14, label='Goal')
        
        # 绘制机器人
        pos = obs['position']
        heading = obs['heading']
        
        robot_circle = Circle(pos, self.robot.radius, fill=False, color='blue', linewidth=2)
        ax.add_patch(robot_circle)
        ax.arrow(pos[0], pos[1], 
            np.cos(heading) * self.robot.radius * 1.5,
            np.sin(heading) * self.robot.radius * 1.5,
            head_width=0.2, head_length=0.1, fc='blue', ec='blue')
        # 全局位置
        robot_circle_global = Circle(pos, self.robot.radius, fill=False, color='blue', linewidth=1.5)
        ax_global.add_patch(robot_circle_global)
        ax_global.arrow(pos[0], pos[1],
            np.cos(heading) * self.robot.radius * 1.2,
            np.sin(heading) * self.robot.radius * 1.2,
            head_width=0.15, head_length=0.08, fc='blue', ec='blue')
        
        # 绘制激光点云
        points = self.lidar.scan_to_points(obs['lidar_raw'], pos, heading)
        ax.scatter(points[:, 0], points[:, 1], c='red', s=2, alpha=0.5)
        
        # 绘制所有候选轨迹
        all_endstates = plan_result['all_endstates']  # [N, 6]
        scores = plan_result['score']
        best_idx = plan_result['best_idx']

        for i, (endstate, score) in enumerate(zip(all_endstates, scores)):
            end_pos_body = endstate[:2]
            c, s = np.cos(heading), np.sin(heading)
            R = np.array([[c, -s], [s, c]])
            end_pos_world = R @ end_pos_body + pos

            # 使用 Poly5Solver2D 绘制完整轨迹段
            traj_poly = Poly5Solver2D(
                pos0=pos,
                vel0=obs['velocity'],
                acc0=np.zeros(2),
                pos1=end_pos_world,
                vel1=np.zeros(2),  # 假设终点速度为零
                acc1=np.zeros(2),  # 假设终点加速度为零
                T=self.primitives.segment_time
            )

            # 生成轨迹点
            t_vals = np.linspace(0, self.primitives.segment_time, num=50)
            traj_points = np.array([traj_poly.get_position(t) for t in t_vals])

            # 根据安全标志改变颜色/样式
            unsafe = False
            if 'safe_flags' in plan_result:
                unsafe = not bool(plan_result['safe_flags'][i])

            if i == best_idx:
                color = 'green'
                lw = 2
                alpha = 1.0
                ls = '-'
            elif unsafe:
                color = 'red'
                lw = 1
                alpha = 0.4
                ls = '--'
            else:
                color = 'gray'
                lw = 1
                alpha = 0.3
                ls = '-'

            ax.plot(traj_points[:, 0], traj_points[:, 1], linestyle=ls, color=color, alpha=alpha, linewidth=lw)

        # 如果存在最近碰撞位置，绘制标记（便于调试）
        if getattr(self, 'last_collision_pos', None) is not None:
            cp = self.last_collision_pos
            ax.plot(cp[0], cp[1], 'rx', markersize=12, markeredgewidth=2, label='Collision')
            ax_global.plot(cp[0], cp[1], 'rx', markersize=10, markeredgewidth=1)

        # 绘制历史轨迹
        if len(self.trajectory) > 1:
            traj = np.array(self.trajectory)
            ax.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1, alpha=0.5)
            ax_global.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1.5, alpha=0.8, label='Trajectory' )
        
        # 设置范围
        margin = 5
        ax.set_xlim(pos[0] - 15, pos[0] + 15)
        ax.set_ylim(pos[1] - 15, pos[1] + 15)
        ax_global.set_xlim(0, self.map_2d.size[0])
        ax_global.set_ylim(0, self.map_2d.size[1])
        ax_global.legend(loc='upper right')
        
        ax.set_title(f'YOPO 2D | Dist to goal: {np.linalg.norm(pos - self.goal):.2f}m')
        ax.legend(loc='upper right')


def test():
    """测试入口"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, help='Model path')
    parser.add_argument('--map_type', type=str, default='forest', help='Map type')
    parser.add_argument('--seed', type=int, default=9, help='Random seed')
    parser.add_argument('--no_vis', action='store_true', help='Disable visualization')
    args = parser.parse_args()
    
    # 查找最新模型
    if args.model is None:
        saved_dir = os.path.join(os.path.dirname(__file__), 'saved')
        if os.path.exists(saved_dir):
            runs = sorted([d for d in os.listdir(saved_dir) if d.startswith('YOPO2D_')])
            if runs:
                latest_run = os.path.join(saved_dir, runs[-1])
                models = [f for f in os.listdir(latest_run) if f.endswith('.pth')]
                if models:
                    args.model = os.path.join(latest_run, sorted(models)[-1])
    
    sim = YopoSimulator2D(model_path=args.model)
    sim.reset(map_type=args.map_type, seed=args.seed)
    
    result = sim.run_episode(visualize=not args.no_vis)
    
    print(f"\n=== Results ===")
    print(f"Success: {result['success']}")
    print(f"Steps: {result['steps']}")
    print(f"Final distance to goal: {result['final_dist']:.2f}m")


if __name__ == "__main__":
    plt.ion()  # 启用交互模式
    test()
