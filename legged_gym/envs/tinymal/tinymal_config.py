from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class tinymalRoughCfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.26] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL0_joint': 0.1,   # [rad]
            'HL0_joint': 0.1,   # [rad]
            'FR0_joint': -0.1 ,  # [rad]
            'HR0_joint': -0.1,   # [rad]

            'FL1_joint': 1.0,     # [rad]
            'HL1_joint': 1.0,   # [rad]
            'FR1_joint': 1.0,     # [rad]
            'HR1_joint': 1.0,   # [rad]

            'FL2_joint': 1.2,   # [rad]
            'HL2_joint': 1.2,    # [rad]
            'FR2_joint': 1.2,  # [rad]
            'HR2_joint': 1.2,    # [rad]
        }
    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'plane'#'trimesh'
    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 20}  # [N*m/rad]
        damping = {'joint': 0.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/tinymal/urdf/tinymal.urdf'
        name = "tinymal"
        foot_name = "foot"
        penalize_contacts_on = ["1_L","2_L"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments=False
    class commands(LeggedRobotCfg.commands):
        class ranges:
            lin_vel_x = [-0.1, 0.1] # min max [m/s]
            lin_vel_y = [-0.1, 0.1]   # min max [m/s]
            ang_vel_yaw = [-0.1, 0.1]    # min max [rad/s]
            heading = [-3.14, 3.14]

    class rewards( LeggedRobotCfg.rewards ):
        
        
        soft_dof_pos_limit = 0.9
        base_height_target = 0.20
        class scales( LeggedRobotCfg.rewards.scales ):
            torques = -0.0002
            dof_pos_limits = -10
            feet_air_time=5
            collision = -1.
            base_height=-0.

class tinymalRoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_tinymal'

