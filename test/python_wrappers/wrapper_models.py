"""Shared inputs for the coupled-chain and root-translation tests."""

POLYNOMIAL_ALGORITHMS = [
    "inverse_dynamics", "crba", "minv", "forward_dynamics", "aba",
    "inverse_dynamics_gradient", "forward_dynamics_gradient",
    "end_effector_pose", "end_effector_pose_gradient",
    "frame_jacobian", "frame_jacobian_dot", "frame_velocity", "frame_acceleration",
    "frame_velocity_gradient", "frame_acceleration_gradient",
    "integrator", "integrator_gradient", "generalized_gravity", "nonlinear_effects",
    "inverse_dynamics_regressor", "com", "ccrba", "energy",
]

_INERTIA = 'ixx="0.3" iyy="0.4" izz="0.5" ixy="0.02" ixz="-0.01" iyz="0.03"'


def _link(name, mass, com):
    return (f'<link name="{name}"><inertial><origin xyz="{com}" rpy="0 0 0"/>'
            f'<mass value="{mass}"/><inertia {_INERTIA}/></inertial></link>')


def _joint(name, kind, parent, child, xyz, rpy, axis):
    return (f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="{axis}"/>'
            '<limit lower="-2000" upper="2000" effort="100" velocity="100"/></joint>')


_SKEW_RAIL = (
    '<robot name="skew_rail"><link name="world"/>'
    + _link("cart", 4.0, "0.05 -0.02 0.1") + _link("slider", 2.5, "-0.03 0.04 0.02")
    + _link("upper", 1.5, "0.0 0.02 0.15") + _link("lower", 1.0, "0.01 0.0 0.12")
    + '<link name="tip"/>'
    + _joint("rail", "prismatic", "world", "cart", "0.3 -0.2 0.5", "0.4 -0.3 0.7", "0.6 0 0.8")
    + _joint("slide", "prismatic", "cart", "slider", "0.1 0.05 0.2", "0.2 0.1 -0.5", "0 1 0")
    + _joint("shoulder", "revolute", "slider", "upper", "0.0 0.1 0.1", "0.3 0 0.2", "0 0 1")
    + _joint("elbow", "revolute", "upper", "lower", "0.05 0 0.3", "0 0.4 0", "0 1 0")
    + '<joint name="tip_fixed" type="fixed"><parent link="lower"/><child link="tip"/>'
      '<origin xyz="0 0 0.25"/></joint></robot>')

_BRANCHING = (
    '<robot name="branching_rail"><link name="world"/>'
    + _link("trunk", 5.0, "0.02 0.01 0.2") + _link("mast", 2.0, "0.0 -0.02 0.3")
    + _link("arm_a", 1.2, "0.1 0 0.02") + _link("arm_b", 1.4, "0 0.12 0.01")
    + _link("hand_b", 0.6, "0.02 0.05 0")
    + _joint("track", "prismatic", "world", "trunk", "-0.4 0.3 0.1", "0 0 0.5", "1 0 0")
    + _joint("lift", "prismatic", "trunk", "mast", "0.1 0 0.2", "0.1 -0.2 0", "0 0 1")
    + _joint("swing_a", "revolute", "mast", "arm_a", "0 0 0.4", "0.2 0 0", "0 1 0")
    + _joint("swing_b", "revolute", "trunk", "arm_b", "0 0.2 0.3", "0 0.3 0.1", "1 0 0")
    + _joint("wrist_b", "revolute", "arm_b", "hand_b", "0 0.25 0", "0.1 0 0", "0 0 1")
    + '</robot>')
