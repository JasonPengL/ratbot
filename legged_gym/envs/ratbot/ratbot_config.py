from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
####################cuda 累加有问题 不准确 无法使用
class RatbotRoughCfg( LeggedRobotCfg ):
    class env(LeggedRobotCfg.env):
        num_observations = 48###############本为48 command添加一个抬腿高度
        num_actions=10
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.06] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            # 'FL_hip_joint': 0.1,   # [rad]
            # 'RL_hip_joint': 0.1,   # [rad]
            # 'FR_hip_joint': -0.1 ,  # [rad]
            # 'RR_hip_joint': -0.1,   # [rad]

            # 'FL_thigh_joint': 0.8,     # [rad]
            # 'RL_thigh_joint': 1.,   # [rad]
            # 'FR_thigh_joint': 0.8,     # [rad]
            # 'RR_thigh_joint': 1.,   # [rad]

            # 'FL_calf_joint': -1.5,   # [rad]
            # 'RL_calf_joint': -1.5,    # [rad]
            # 'FR_calf_joint': -1.5,  # [rad]
            # 'RR_calf_joint': -1.5,    # [rad]
            'fl_joint_1':0.4,
            'fl_joint_1_1':0.4,
            'fr_joint_1':0.4,
            'fr_joint_1_1':0.4,
            'bl_joint_1':-0.4,
            'bl_joint_1_1':-0.4,
            'br_joint_1':-0.4,
            'br_joint_1_1_1':-0.4,
            # 'head_joint_1':0,
            # 'head_joint_2':0,
            'waist_joint_1':0,
            'waist_joint_2':0,
            # 'fl_thigh_joint':-0.,
            # 'fl_calf_joint':-0.,
            # 'fr_thigh_joint':0.,
            # 'fr_calf_joint':0.,
            # 'bl_thigh_joint':0.,
            # 'bl_calf_joint':0.,
            # 'br_thigh_joint':-0.,
            # 'br_calf_joint':-0.,
            # 'head1_joint':0,
            # 'head2_joint':0,
            # 'waist1_joint':0,
            # 'waist2_joint':0,

        }
    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'plane'#'trimesh'
        measure_heights = False
    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 0.15}  # [N*m/rad]0.15 0.2  0.04
        damping = {'joint': 0.001}     # [N*m*s/rad]0.001
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25#1#0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4#4    #dt默认为5ms

    class asset( LeggedRobotCfg.asset ):
        # file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/ratbot_open_2/urdf/ratbot_open_2.urdf'
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/ratbot4_headless/urdf/ratbot_1.urdf'
        name = "ratbot_1"
        foot_name = 'foot'#"foot"
        penalize_contacts_on = ["link_1",'link_1_1']#['thigh','calf']#["link_1",'link_1_1']
        terminate_after_contacts_on = ["base",'base_link','head_link_2','b_body_link','link_1_1']
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments=False
    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.02
        kappa_gait_probs=0.07
        gait_vel_sigma = 10
        gait_force_sigma = 0.001
        tracking_sigma=0.01
        class scales( LeggedRobotCfg.rewards.scales ):
            torques = -20#50
            dof_pos_limits = -1.0
            feet_air_time = 10#10#10.0
            tracking_lin_vel = 1.0
            tracking_ang_vel = 1
            collision=-10
            lin_vel_z = -10.0
            mimic=1#1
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
            # feet_clearance_cmd_linear=-0.5#-20000#10000
            
    class commands( LeggedRobotCfg.commands ):
        num_commands=6
        heading_command=True
        curriculum=True
        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [0.0, 0.1] # min max [m/s]
            lin_vel_y = [0, 0]   # min max [m/s]
            ang_vel_yaw = [-0.4,0.4]#[-0.2, 0.2]    # min max [rad/s]
            heading = [-3.14, 3.14]
            footswing_height_range = [7, 15]
            body_height_range= [55,60]#30-70mm
    class domain_rand(LeggedRobotCfg.domain_rand):
        max_push_vel_xy=0.05
    # class normalization(LeggedRobotCfg.normalization):
        
    #     class obs_scales(LeggedRobotCfg.normalization.obs_scales):
    #         lin_vel = 10.0
    #         ang_vel = 1
    #         dof_pos = 1.0
    #         dof_vel = 0.1
    #         height_measurements = 5.0
            # footswing_height=10
            # footswing_height=10
class RatbotRoughCfgPPO( LeggedRobotCfgPPO ):
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_ratbot'

