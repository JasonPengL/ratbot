2024.10.11 16:36
奖励系数：
torques = -20#50
            dof_pos_limits = -1.0
            feet_air_time = 10#10#10.0
            tracking_lin_vel = 1.0
            tracking_ang_vel = 1
            collision=-10
            lin_vel_z = -10.0
            mimic=1
            ang_vel_xy = -0.005
            # ang_vel_xy = -0.5
            action_rate = -0.02
            dof_acc=-2.5e-7
            # ang_vel_xy = -0.10
            # collision = -100
            # lin_vel_z = -20
            # torques = -20
            # dof_pos_limits = -10.0
            feet_air_time =  10
            # tracking_lin_vel = 1.0
            # tracking_ang_vel = 1
            # tracking_contacts_shaped_vel=0.5
            tracking_contacts_shaped_force=1
动作不连贯，提高关节惩罚     action_rate 系数1.1
2024.10.11 17：12
修改关节限位由 1.5-0.8  机体高度 55-60
有所改善
/home/jdx/legged_gym/logs/rough_ratbot/Oct11_17-48-54_/model_1500.pt
2024.10.11 18：11
提高关节惩罚
action_rate 系数1.5 dof_acc 1.5
2024.10.11 22:55
检查发现target正常 提高mimic系数 鼓励跟踪 由1提高到2  
效果不好 继续提高action_rate 系数2 dof_acc 2 

2024.10.11 23：43
继续提高action_rate 系数2.5 dof_acc 2.5 15000轮
明天试试直接提高reward系数(未尝试)

2024.10.12 09:48
提高self.Ts=64*2到self.Ts=64*1.5 ##Ts>64*2.5会导致学不会（好转）


动作不连贯，提高关节惩罚（可能是步态周期太长，腿必须快速运动保持稳定）

2024.10.12 10：05
降低关节惩罚action_rate 系数1.5 dof_acc 1.5 1500轮 （1.5太大 改为1.1）


2024.10.12 16:50
加入小腿触地结束惩罚






