"""Build a dense project-order function in an isolated optional environment."""
import json
from pathlib import Path
import subprocess
import sys

PIN = '433b3e9f441ef3ad315e4cfb49a30a4fca811cc2'


def check_source(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != PIN or git('status', '--porcelain', '--', 'cusadi2'):
        raise RuntimeError(f'cuSADi2 requires a clean source package at {PIN}')


def pin_function(ca, spec, q, v, t):
    import pinocchio as pin
    import pinocchio.casadi as cp
    model = (pin.buildModelFromUrdf(spec['urdf'], pin.JointModelFreeFlyer())
             if spec['floating'] else pin.buildModelFromUrdf(spec['urdf']))
    if (model.nq, model.nv) != (q.numel(), spec['nv']):
        raise ValueError('Pinocchio dimensions differ')
    cm = cp.Model(model)
    data = cm.createData()
    if spec['operation'] == 'forward_dynamics':
        return cp.aba(cm, data, q, v, t)
    if spec['operation'] == 'inverse_dynamics':
        return cp.rnea(cm, data, q, v, t)
    cp.forwardKinematics(cm, data, q)
    cp.updateFramePlacements(cm, data)
    frame = data.oMf[model.getFrameId(spec['target'])]
    r = frame.rotation
    return ca.vertcat(frame.translation, ca.atan2(r[2, 1], r[2, 2]),
                      ca.atan2(-r[2, 0], ca.sqrt(r[2, 2]**2 + r[2, 1]**2)),
                      ca.atan2(r[1, 0], r[0, 0]))


def jax_function(ca, spec, q, v, t, native_q):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import mujoco
    from cusadi2.jax import rbd, jax_function as trace
    jax.config.update('jax_enable_x64', True)
    m = mujoco.MjModel.from_xml_path(spec['xml'])
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    m.geom_contype[:] = m.geom_conaffinity[:] = 0
    m.dof_damping[:] = m.dof_frictionloss[:] = m.dof_armature[:] = m.jnt_stiffness[:] = 0
    m.opt.gravity[:] = [0, 0, -9.81]
    model = rbd.RigidBodyModel.from_mujoco(m)
    op = spec['operation']

    def evaluate(pos, vel, third):
        if op == 'forward_dynamics':
            return model.forward_dynamics(pos, vel, third)
        if op == 'inverse_dynamics':
            return model.inverse_dynamics(pos, vel, third)
        xyz, rot = model.forward_kinematics(pos)
        r = rot.reshape(-1, 3, 3)[spec['body']]
        return jnp.concatenate((xyz.reshape(-1, 3)[spec['body']], jnp.stack((
            jnp.arctan2(r[2, 1], r[2, 2]), jnp.arctan2(-r[2, 0], jnp.sqrt(r[2, 2]**2 + r[2, 1]**2)),
            jnp.arctan2(r[1, 0], r[0, 0])))))

    args = np.zeros(m.nq), np.zeros(m.nv), np.zeros(m.nv)
    if spec['floating']:
        args[0][3] = 1
    traced = trace(evaluate)._trace(args)
    raw = ca.Function('raw', traced['syms'], [traced['ys'][0]])
    # A count-only graph shares the identical trace. Its input already has a
    # unit quaternion and native joint, velocity and force coordinates. The
    # tangent retraction uses xyzw internally, so expose its result as wxyz.
    if spec['floating']:
        native_q = ca.vertcat(native_q[:3], native_q[6], native_q[3:6], native_q[7:])
    native = raw(native_q, v, t)
    # Include chart conversion in the measured plan, including the moving
    # frame contribution to acceleration. Inputs and result are project order.
    dynamics = not op.startswith('end_effector_pose')
    if spec['floating']:
        x, y, z, w = (q[i] for i in range(3, 7))
        skew = ca.skew(q[3:6])
        R = ca.SX.eye(3) + 2 * (w * skew + skew @ skew)
        q = ca.vertcat(q[:3], w, x, y, z, q[7:])
        if dynamics:
            drift = ca.cross(v[3:6], v[:3])
            lin = t[:3] + drift if op == 'inverse_dynamics' else t[:3]
            t = ca.vertcat(R @ lin, t[3:])
            v = ca.vertcat(R @ v[:3], v[3:])
    qi, vi = spec['qi'], spec['vi']
    if sorted(qi) != list(range(m.nq)) or sorted(vi) != list(range(m.nv)):
        raise ValueError('joint mapping is not a permutation')
    order = np.argsort(vi).tolist()
    result = raw(q[np.argsort(qi).tolist()], v[order], t[order])
    if not dynamics:
        return result, native
    result = result[vi]
    if spec['floating']:
        linear = R.T @ result[:3]
        if op == 'forward_dynamics':
            linear -= drift
        result = ca.vertcat(linear, result[3:])
    return result, native


def retract_second_order(ca, q, delta, floating):
    """Second-order Taylor polynomial of the right SE(3) retraction at zero.

    The translational term is R V(omega) v. Omitting omega x v / 2
    drops mixed base derivatives. Quaternion order is xyzw.
    """
    if not floating:
        return q + delta
    u, w = q[3:6], q[6]
    skew = ca.skew(u)
    rotation = ca.SX.eye(3) + 2 * (w * skew + skew @ skew)
    v, omega = delta[:3], delta[3:6]
    pos = q[:3] + rotation @ (v + .5 * ca.cross(omega, v))
    scale = 1 - ca.dot(omega, omega) / 8
    vec = scale * u + .5 * (w * omega + ca.cross(u, omega))
    return ca.vertcat(pos, vec, scale * w - .5 * ca.dot(u, omega), q[7:] + delta[6:])


def export(folder):
    import casadi as ca
    spec = json.loads((folder/'request.json').read_text())
    nq, nv = spec['nq'], spec['nv']
    row = ca.SX.sym('row', spec['width'])
    native_q = q = row[:nq]
    if spec['floating']:
        q = ca.vertcat(q[:3], q[3:7] / ca.norm_2(q[3:7]), q[7:])
    v, t = ((row[nq:nq+nv], row[nq+nv:]) if spec['width'] > nq
            else (ca.SX.zeros(nv), ca.SX.zeros(nv)))
    hessian = spec['operation'] == 'end_effector_pose_hessian'
    if hessian:
        delta = ca.SX.sym('delta', nv)
        q = retract_second_order(ca, q, delta, spec['floating'])
        native_q = retract_second_order(ca, native_q, delta, spec['floating'])
    if spec['backend'] == 'cusadi2_pin':
        value = pin_function(ca, spec, q, v, t)
        native = pin_function(ca, spec, native_q, v, t) if spec['floating'] else value
        import pinocchio
        version = pinocchio.__version__
    else:
        import cusadi2
        check_source(Path(cusadi2.__file__).resolve().parents[1])
        value, native = jax_function(ca, spec, q, v, t, native_q)
        import jax
        version = jax.__version__

    def dense(expr):
        if hessian:
            # Both graphs keep the same tangent derivative and dense output.
            blocks = [ca.reshape(ca.hessian(expr[i], delta)[0].T, nv * nv, 1) for i in range(6)]
            expr = ca.substitute(ca.vertcat(*blocks), delta, ca.DM.zeros(nv))
        return ca.Function('dense', [row], [ca.densify(expr)])

    f = dense(value)
    native_count = f.n_instructions() if native is value else dense(native).n_instructions()
    if f.nnz_in(0) != spec['width'] or f.nnz_out(0) != spec['output']:
        raise ValueError('sparse or incorrect boundary')
    f.save(str(folder/'function.casadi'))
    (folder/'frontend.json').write_text(json.dumps(dict(
        frontend_version=version, casadi=ca.__version__,
        native_instructions=native_count, dense_instructions=f.n_instructions())))


def lower(folder):
    import casadi as ca
    import cusadi2
    check_source(Path(cusadi2.__file__).resolve().parents[1])
    fn = ca.Function.load(str(folder/'function.casadi'))
    cusadi2.write_kernel_source(str(folder/'kernel.cu'), dtype='float')
    cusadi2.write_plan(fn, str(folder/'dense.plan'), max_live=cusadi2.device_max_live('float', 0))
    (folder/'lower.json').write_text(json.dumps(dict(include=cusadi2.INCLUDE_DIR,
        commit=PIN, plan_casadi=ca.__version__, instructions=fn.n_instructions())))


if __name__ == '__main__':
    {'export': export, 'lower': lower}[sys.argv[1]](Path(sys.argv[2]))
