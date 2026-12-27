#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 1: estimate added payload mass, location, and box CoM shift.

Read-only by default. Optional YAML-gated one-shot payload model update.

Use the filtered assembly_cog WrenchStamped directly in near-level hover.
The leader's unstamped model_error_estimate supplies only mass and CoG metadata.
Raw observer mass topics are unchanged. Corrected topics and payload geometry
use dm = -Fz / gravity - ~mass_bias (kg, default 0). Positive bias subtracts
an overestimate. Torque baselines are separate, in N m.
Formation positions use leader CoG axes. Box positions use box-root axes.
"""

import math
import time
import collections
import statistics
import threading
from std_srvs.srv import SetBool, SetBoolResponse
from tf.transformations import euler_from_quaternion
import rospy
import tf2_ros
from geometry_msgs.msg import WrenchStamped, PoseStamped
from std_msgs.msg import Float32MultiArray, Float64, Float64MultiArray
from aerial_robot_msgs.msg import PoseControlPid

PID_TOPIC = '/assemble/debug/pose/pid'
WRENCH_TOPIC = '/assemble/formation_observer/est_ext_wrench'
MODEL_TOPIC = '/beetle1/unified_control/model_error_estimate'


def vec3(transform):
    t = transform.transform.translation
    return (t.x, t.y, t.z)


def inverse_pwm(pwm_us, voltage, ref):
    """Exact inverse of the SQRT_MODE command law, not a thrust measurement."""
    vref, c0, c1, c2 = (float(ref[k]) for k in
                         ('voltage', 'polynominal0', 'polynominal1', 'polynominal2'))
    p = float(pwm_us) / 20.0
    if not all(math.isfinite(x) for x in (voltage, vref, c0, c1, c2, p)) or voltage <= 0 or vref <= 0 or c2 <= 0:
        raise ValueError('invalid voltage or motor coefficients')
    if 2*c2*p+c1 < 0:
        raise ValueError('PWM outside increasing calibration branch')
    f = (c0 + (c1*p+c2*p*p)/10.0)*(voltage/vref)**2
    if not math.isfinite(f) or f < 0:
        raise ValueError('invalid reconstructed thrust')
    return f


def reconstruct(pwm, angles, voltage, refs, min_us, max_us, min_thrust):
    n = 4
    if len(angles) != n or len(pwm) not in (n, 2*n) or any(pwm[n:]):
        raise ValueError('unexpected rotor count or nonzero trailing PWM components')
    if not math.isfinite(voltage) or voltage <= 0:
        raise ValueError('invalid voltage')
    ref = min(refs, key=lambda r: abs(float(r['voltage'])-voltage))
    out = []
    for p, theta in zip(pwm[:n], angles):
        if not math.isfinite(theta) or abs(theta) > math.pi:
            raise ValueError('invalid measured gimbal angle')
        # Conservative validity gate: no idle or clipped samples in this observer.
        if not min_us + 1 < p < max_us - 1:
            raise ValueError('idle or clipped PWM')
        f = inverse_pwm(p, voltage, ref)
        if f <= min_thrust + 0.05:
            raise ValueError('minimum thrust clamp')
        out.extend((f, theta))
    return out


def start_integrated_pwm_bridge():
    import rospy
    from spinal.msg import Pwms
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32, Float32MultiArray

    sim = bool(rospy.get_param('~pwm_simulation', rospy.get_param('/use_sim_time', False)))
    angle_age = float(rospy.get_param('~angle_max_age', 0.30))
    voltage_age = float(rospy.get_param('~voltage_max_age', 1.5))
    if not (0 < angle_age <= 0.30 and 0 < voltage_age <= 3.0):
        raise ValueError('invalid age limits')

    class Module:
        def __init__(self, module_id):
            self.ns = '/beetle%d' % module_id
            self.lock = threading.Lock()
            self.angle = self.voltage = None
            self.sim_change = None
            cfg = rospy.get_param(self.ns + '/motor_info')
            if int(cfg['pwm_conversion_mode']) != 0:
                raise ValueError(self.ns + ': only SQRT_MODE supported')
            self.min_us = 2000*float(cfg['min_pwm'])
            self.max_us = 2000*float(cfg['max_pwm'])
            self.min_thrust = float(cfg.get('min_thrust', 0.0))
            self.refs = [cfg['ref%d' % i] for i in range(1, int(cfg['vel_ref_num'])+1)]
            if not self.refs or not (0 < self.min_us < self.max_us <= 2000):
                raise ValueError(self.ns + ': invalid motor calibration')
            for r in self.refs:
                if not all(math.isfinite(float(r[k])) for k in ('voltage','polynominal0','polynominal1','polynominal2')) or float(r['voltage']) <= 0 or float(r['polynominal2']) <= 0:
                    raise ValueError(self.ns + ': invalid reference coefficients')
            self.pub = rospy.Publisher(self.ns + '/pwm_observer_thrust', Float32MultiArray, queue_size=1)
            self.subs = [rospy.Subscriber(self.ns + '/joint_states', JointState, self.on_joint, queue_size=1)]
            if sim:
                # Gazebo Spinal uses motor_info_[0].voltage by default, then
                # changes via set_sim_voltage. Make the experiment reproducible:
                # explicitly set voltage at startup, and track subsequent commands.
                voltage = float(rospy.get_param('~sim_voltage_%d' % module_id,
                                   rospy.get_param('~sim_voltage', self.refs[0]['voltage'])))
                if not math.isfinite(voltage) or voltage <= 0:
                    raise ValueError('invalid simulation voltage')
                self.subs.append(rospy.Subscriber(self.ns + '/set_sim_voltage', Float32, self.on_sim_voltage, queue_size=1))
                self.sim_pub = rospy.Publisher(self.ns + '/set_sim_voltage', Float32, queue_size=1, latch=True)
                self.sim_pub.publish(Float32(data=voltage))
                rospy.loginfo('%s: set Gazebo voltage %.3f V (start on ground)', self.ns, voltage)
            else:
                self.subs.append(rospy.Subscriber(self.ns + '/battery_voltage_status', Float32, self.on_voltage, queue_size=1))
            self.subs.append(rospy.Subscriber(self.ns + '/motor_pwms', Pwms, self.on_pwm, queue_size=1))

        def on_voltage(self, msg):
            with self.lock:
                self.voltage = (
                    time.monotonic(),
                    float(msg.data)
                )

        def on_sim_voltage(self, msg):
            now = rospy.Time.now()
            with self.lock:
                if self.voltage is None or abs(self.voltage[1] - float(msg.data)) > 1e-6:
                    self.sim_change = now
                self.voltage = (now, float(msg.data))

        def on_joint(self, msg):
            names = dict(zip(msg.name, msg.position))
            a = [names.get('gimbal%d' % i, math.nan)
                 for i in range(1, 5)]

            if not all(math.isfinite(x) for x in a) or (not sim and msg.header.stamp == rospy.Time()):
                with self.lock:
                    self.angle = None
                return

            with self.lock:
                now = rospy.Time.now()

                stamp = (
                    msg.header.stamp
                    if msg.header.stamp != rospy.Time()
                    else now
                )

                self.angle = (stamp, a, time.monotonic())
        def on_pwm(self, msg):
            with self.lock:
                now = rospy.Time.now()
                now_mono = time.monotonic()

                a, v, change = (
                    self.angle,
                    self.voltage,
                    self.sim_change
                )

            result = []

            try:
                if a is None or v is None:
                    raise ValueError('missing joints or voltage')

                header_age = (now - a[0]).to_sec()

                if sim:
                    if not 0 <= header_age <= angle_age:
                        raise ValueError('stale simulation joints')

                    if change is None or (now-change).to_sec() < 0.65:
                        raise ValueError('simulation voltage settling')

                else:
                    receipt_age = now_mono - a[2]

                    if not 0 <= receipt_age <= angle_age:
                        raise ValueError(
                            'stale joints: %.3f s' % receipt_age
                        )

                    if not -0.05 <= header_age <= angle_age:
                        raise ValueError(
                            'joint clock error: %.3f s' % header_age
                        )

                    if not 0 <= now_mono-v[0] <= voltage_age:
                        raise ValueError('stale battery voltage')

                result = reconstruct(
                    list(msg.motor_value),
                    a[1],
                    v[1],
                    self.refs,
                    self.min_us,
                    self.max_us,
                    self.min_thrust
                )

            except (ValueError, TypeError, KeyError, ZeroDivisionError) as e:
                rospy.logwarn_throttle(
                    2.0, self.ns + ': ' + str(e)
                )

            self.pub.publish(Float32MultiArray(data=result))


    import rosgraph
    publishers, _, _ = rosgraph.Master(rospy.get_name()).getSystemState()
    for topic, nodes in publishers:
        if topic in ('/beetle1/pwm_observer_thrust', '/beetle3/pwm_observer_thrust') and nodes:
            raise RuntimeError('Stop the other PWM bridge first: %s %s' % (topic, nodes))
    modules = [Module(i) for i in (1, 3)]
    rospy.loginfo('Integrated PWM observer bridge active: %s, measured joint angles, no MCU changes', 'Gazebo' if sim else 'real')
    return modules


PC_SPINAL_COMPONENT_COUNT = 8  # 4 physical rotors, (horizontal, vertical)
PC_SPINAL_PID_FIELDS = ('roll_p', 'roll_i', 'roll_d', 'pitch_p',
                       'pitch_i', 'pitch_d', 'yaw_d')


def reconstruct_pc_spinal(base, pid, yaw_pi, min_thrust=0.0, max_thrust=None):
    """Pre-saturation PC+Spinal target, not measured thrust. Output [N, rad] pairs."""
    n = PC_SPINAL_COMPONENT_COUNT
    if len(base) != n or len(pid) != n or len(yaw_pi) != n:
        raise ValueError('expected eight vectoring components')
    if any(len(row) != len(PC_SPINAL_PID_FIELDS) for row in pid):
        raise ValueError('unexpected PID layout')
    components = [float(b) + 0.001 * sum(row) + float(y)
                  for b, row, y in zip(base, pid, yaw_pi)]
    if not all(math.isfinite(v) for v in components):
        raise ValueError('nonfinite thrust')
    out = []
    for i in range(0, n, 2):
        h, z = components[i:i+2]
        thrust = math.hypot(h, z)
        if z <= 0 or thrust <= min_thrust + 0.05:
            raise ValueError('idle/reverse/minimum thrust target')
        if max_thrust is not None and thrust >= max_thrust:
            raise ValueError('target above evaluation bound')
        out.extend((thrust, math.atan2(-h, z)))
    return out


def pc_spinal_yaw_pi(command, yaw_d_milli, matrix_z_milli):
    """Spinal uses the largest positive mapped yaw-D gain as denominator."""
    if len(matrix_z_milli) != PC_SPINAL_COMPONENT_COUNT:
        raise ValueError('expected eight allocation rows')
    if not math.isfinite(command):
        raise ValueError('nonfinite yaw command')
    gains = [float(z)*0.001*float(yaw_d_milli)*0.001
             for z in matrix_z_milli]
    if not all(math.isfinite(v) for v in gains):
        raise ValueError('nonfinite yaw gains')
    peak = max(gains)
    if peak <= 1e-6:
        return [0.0] * PC_SPINAL_COMPONENT_COUNT
    return [command * v / peak for v in gains]


class RotorTelemetry:
    """Use the existing PC+Spinal magnitude with independent joint/PWM gates.

    Called only with the module lock held. Joint stamps use ROS time, receipt
    times use the bridge clock (simulated ROS time or real monotonic time).
    """
    def __init__(self, cfg, max_age):
        self.lo = 2000.0 * float(cfg['min_pwm'])
        self.hi = 2000.0 * float(cfg['max_pwm'])
        if not 0 < self.lo + 2 < self.hi <= 2000 or self.lo <= 0:
            raise ValueError('invalid motor PWM bounds')
        self.age = max_age
        self.joint = self.pwm = self.output = None
        self.inhibit_until = -1.0
        self.names = ['gimbal%d' % i for i in range(1, 5)]

    def joints(self, msg, now, ros_now):
        stamp = msg.header.stamp.to_sec()
        prev, self.joint = self.joint, None
        if (stamp <= 0 or not -0.05 <= ros_now - stamp <= self.age or
                (prev and stamp < prev[1]) or len(msg.name) != len(msg.position)
                or any(msg.name.count(k) != 1 for k in self.names)):
            return False
        values = [msg.position[msg.name.index(k)] for k in self.names]
        if not all(math.isfinite(a) and abs(a) <= math.pi for a in values):
            return False
        self.joint = (now, stamp, values)
        return True

    def pulses(self, values, now):
        self.pwm = None
        if (len(values) not in (4, 8) or any(values[4:]) or
                not all(self.lo + 1 < v < self.hi - 1 for v in values[:4])):
            return False
        self.pwm = now
        return True

    def fresh(self, now, ros_now):
        return (self.joint is not None and self.pwm is not None and
                0 <= now - self.joint[0] <= self.age and
                -0.05 <= ros_now - self.joint[1] <= self.age and
                0 <= now - self.pwm <= self.age)

    def fuse(self, targets, now, ros_now):
        if not self.fresh(now, ros_now):
            raise ValueError('missing/stale joints or missing/stale/clipped PWM')
        out = list(targets)
        out[1::2] = self.joint[2]
        self.output = now
        return out


def start_integrated_pc_spinal_bridge(measured=False):
    """Reconstruct from existing ROS telemetry; no MCU or actuator writes."""
    import rosgraph
    from spinal.msg import FourAxisCommand, RollPitchYawTerms, TorqueAllocationMatrixInv

    sim = bool(rospy.get_param('/use_sim_time', False))
    clock = (lambda: rospy.Time.now().to_sec()) if sim else time.monotonic
    max_age = float(rospy.get_param('~pc_spinal_max_age', 0.20))
    if not 0 < max_age <= 0.30:
        raise ValueError('pc_spinal_max_age must be in (0, 0.30] seconds')
    bound = rospy.get_param('~pc_spinal_max_target_thrust', None)
    if bound is not None:
        bound = float(bound)
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError('invalid pc_spinal_max_target_thrust')

    if measured:
        from sensor_msgs.msg import JointState
        from spinal.msg import Pwms
    # Existing C++ subscriber retains the historical PWM topic name.
    topics = ['/beetle%d/pwm_observer_thrust' % i for i in (1, 3)]
    publishers, _, _ = rosgraph.Master(rospy.get_name()).getSystemState()
    for topic, nodes in publishers:
        if topic in topics and nodes:
            raise RuntimeError('Stop the other observer bridge first: %s %s' %
                               (topic, nodes))

    class Module:
        def __init__(self, module_id):
            self.ns = '/beetle%d' % module_id
            self.lock = threading.Lock()
            self.guard = None
            if measured:
                motor_cfg = rospy.get_param(self.ns + '/motor_info')
                self.guard = RotorTelemetry(motor_cfg, max_age)
                if 'min_thrust' not in motor_cfg:
                    raise ValueError(self.ns + ': missing motor_info/min_thrust')
            self.gain = None
            self.matrix = None
            self.command = None
            self.min_thrust = float(rospy.get_param(
                self.ns + '/motor_info/min_thrust', 0.0))
            if not math.isfinite(self.min_thrust) or self.min_thrust < 0:
                raise ValueError(self.ns + ': invalid min_thrust')
            self.pub = rospy.Publisher(
                self.ns + '/pwm_observer_thrust', Float32MultiArray, queue_size=1)
            self.subs = [
                rospy.Subscriber(self.ns + '/rpy/gain', RollPitchYawTerms,
                                 self.on_gain, queue_size=1),
                rospy.Subscriber(self.ns + '/torque_allocation_matrix_inv',
                                 TorqueAllocationMatrixInv, self.on_matrix, queue_size=1),
                rospy.Subscriber(self.ns + '/four_axes/command', FourAxisCommand,
                                 self.on_command, queue_size=1),
                rospy.Subscriber(self.ns + '/rpy/pid', RollPitchYawTerms,
                                 self.on_pid, queue_size=1),
            ]

            if measured:
                self.subs.extend([
                    rospy.Subscriber(self.ns + '/joint_states', JointState, self.on_angles, queue_size=1),
                    rospy.Subscriber(self.ns + '/motor_pwms', Pwms, self.on_pulses, queue_size=1)])

        def invalidate(self, why):
            self.guard.output = None
            self.guard.inhibit_until = clock() + 0.35
            self.pub.publish(Float32MultiArray(data=[]))
            rospy.logwarn_throttle(2.0, self.ns + ': ' + why)

        def on_angles(self, msg):
            with self.lock:
                if not self.guard.joints(msg, clock(), rospy.Time.now().to_sec()):
                    self.invalidate('invalid joint feedback')

        def on_pulses(self, msg):
            with self.lock:
                if not self.guard.pulses(msg.motor_value, clock()):
                    self.invalidate('idle, saturated or invalid PWM')

        def healthy(self):
            with self.lock:
                now = clock()
                return (now >= self.guard.inhibit_until and self.guard.output is not None and
                        0 <= now - self.guard.output <= max_age and
                        self.guard.fresh(now, rospy.Time.now().to_sec()) and
                        self.command is not None and 0 <= now - self.command[0] <= max_age and
                        self.matrix is not None and 0 <= now - self.matrix[0] <= max_age)

        def on_gain(self, msg):
            # Unified cascade sends one torque-level gain row. Do not guess
            # from an unrelated independent-mode per-component gain packet.
            with self.lock:
                self.gain = msg.motors[0].yaw_d if len(msg.motors) == 1 else None
                if self.gain is None:
                    self.command = None

        def on_matrix(self, msg):
            with self.lock:
                if len(msg.rows) != PC_SPINAL_COMPONENT_COUNT:
                    self.matrix = None
                    self.command = None
                else:
                    self.matrix = (clock(), tuple(row.z for row in msg.rows))

        def on_command(self, msg):
            with self.lock:
                now = clock()
                self.command = None
                try:
                    if self.gain is None or self.matrix is None:
                        raise ValueError('waiting for unified cascade gain/allocation matrix')
                    if not 0 <= now - self.matrix[0] <= max_age:
                        raise ValueError('stale allocation matrix')
                    base = tuple(msg.base_thrust)
                    if len(base) != PC_SPINAL_COMPONENT_COUNT or len(msg.angles) != 3:
                        raise ValueError('unexpected PC command dimensions')
                    if not all(math.isfinite(v) for v in base):
                        raise ValueError('nonfinite PC command')
                    # Snapshot yaw mapping when PC command arrives, as Spinal does.
                    yaw = pc_spinal_yaw_pi(float(msg.angles[2]), self.gain,
                                           self.matrix[1])
                    self.command = (now, base, yaw)
                except (ValueError, TypeError) as exc:
                    rospy.logwarn_throttle(2.0, self.ns + ': ' + str(exc))

        def on_pid(self, msg):
            with self.lock:
                now = clock()
                command = self.command
                matrix = self.matrix
                result = []
                try:
                    if command is None or not 0 <= now - command[0] <= max_age:
                        raise ValueError('stale/missing PC command or cascade gain')
                    if matrix is None or not 0 <= now - matrix[0] <= max_age:
                        raise ValueError('stale/missing allocation matrix')
                    pid = [[getattr(row, field) for field in PC_SPINAL_PID_FIELDS]
                           for row in msg.motors]
                    targets = reconstruct_pc_spinal(command[1], pid, command[2],
                                                     self.min_thrust, bound)
                    result = (self.guard.fuse(targets, now, rospy.Time.now().to_sec())
                              if measured else targets)
                except (ValueError, TypeError, AttributeError) as exc:
                    rospy.logwarn_throttle(2.0, self.ns + ': ' + str(exc))
                if measured and not result:
                    self.guard.output = None
                    self.guard.inhibit_until = now + 0.35
                # Empty array invalidates input; C++ timeout handles silence.
                self.pub.publish(Float32MultiArray(data=result))

    modules = [Module(i) for i in (1, 3)]
    if measured:
        rospy.logwarn('PC+Spinal target magnitude, measured angle, PWM saturation gate. '
                      'No direct thrust measurement or gyro reconstruction.')
        return modules
    rospy.logwarn('Integrated PC+Spinal target bridge active (approximation; '
                  'no gyro/saturation or actual servo-angle reconstruction)')
    return modules


def select_observer_thrust_source():
    """Respect the controller's startup input mode; reject incompatible modes."""
    flags = [bool(rospy.get_param('/beetle%d/controller/spinal_observer_input' % i, False))
             for i in (1, 3)]
    if flags[0] != flags[1]:
        raise RuntimeError('BEETLE1 and BEETLE3 spinal_observer_input must match')
    source = rospy.get_param('~observer_thrust_source', 'pc_spinal' if flags[0] else 'qp')
    if rospy.get_param('~expected_pc_spinal', False) and source != 'pc_spinal_measured':
        raise RuntimeError('Wrong calibration file: expected pc_spinal_measured')
    if source not in ('pc_spinal', 'pc_spinal_measured', 'pwm', 'qp'):
        raise ValueError('observer_thrust_source must be pc_spinal, pc_spinal_measured, pwm or qp')
    if (source != 'qp') != flags[0]:
        raise RuntimeError('Selected source requires matching controller spinal_observer_input '
                           '(true for pc_spinal/pwm; false for qp), restart controllers')
    if source in ('pc_spinal', 'pc_spinal_measured'):
        if source == 'pc_spinal_measured':
            sim = rospy.get_param('/use_sim_time', False)
            expected = 'simulation' if sim else 'hardware'
            if type(sim) is not bool or rospy.get_param('~experiment_mode', '') != expected:
                raise RuntimeError('experiment_mode must match /use_sim_time')
        # Legacy target-angle data must not be used for model updates.
        for i in (1, 3):
            prefix = '/beetle%d/controller/' % i
            if rospy.get_param(prefix + 'unified_external_wrench_feedback', True):
                raise RuntimeError('PC+Spinal evaluation requires external wrench '
                                   'feedback OFF on both controllers; restart controllers')
            if source == 'pc_spinal' and rospy.get_param(prefix + 'online_payload_update/enabled', False):
                raise RuntimeError('PC+Spinal evaluation requires online payload update '
                                   'OFF on both controllers; restart controllers')
    return source


class MassEstimationNode:
    def __init__(self):
        self.model_mass = float(rospy.get_param('~model_mass', 8.0))
        self.gravity = float(rospy.get_param('~gravity', 9.797))
        self.mass_bias = float(rospy.get_param('~mass_bias', 0.0))
        self.observer_max_age = float(rospy.get_param('~observer_max_age', 0.20))
        if not math.isfinite(self.mass_bias):
            raise ValueError('mass_bias must be finite (kg)')
        if not 0 < self.observer_max_age <= 1.0:
            raise ValueError('observer_max_age must be in (0, 1] seconds')
        self.model_snapshot = None
        self.i_baseline = float(rospy.get_param('~i_baseline', 0.0))
        self.box_model_mass = float(rospy.get_param('~box_model_mass', 1.5))
        self.beetle1_mass = float(rospy.get_param('~beetle1_mass', 3.25))
        self.beetle3_mass = float(rospy.get_param('~beetle3_mass', 3.25))
        self.min_payload_mass = float(rospy.get_param('~min_payload_mass', 0.20))
        # Use a nonblocking TF lookup; never stall the 40 Hz observer callback.
        self.tf_max_age = float(rospy.get_param('~tf_max_age', 0.30))
        if not 0 < self.tf_max_age <= 1.0:
            raise ValueError('tf_max_age must be in (0, 1] seconds')
        self.current_model_mass = self.model_mass
        self.last_position_status = None
        self.last_position_status_time = -1.0
        self.last_position_sample_time = -1.0
        self.last_valid_position_time = -1.0
        self.leader_frame = rospy.get_param('~leader_frame', 'beetle1/cog')
        self.box_cog_frame = rospy.get_param('~box_cog_frame', 'beetle2/cog')
        self.box_root_frame = rospy.get_param('~box_root_frame', 'beetle2/root')
        self.follower_frame = rospy.get_param('~follower_frame', 'beetle3/cog')
        self.require_torque_enabled = bool(rospy.get_param('~require_torque_enabled', True))
        self.torque_param = rospy.get_param(
            '~torque_param',
            '/beetle1/controller/formation_observer/enable_torque_observer')
        self.tau_x_baseline = float(
            rospy.get_param('~tau_x_baseline', 0.0))
        self.tau_y_baseline = float(
            rospy.get_param('~tau_y_baseline', 0.0))

        if not all(math.isfinite(v) and v > 0 for v in (
                self.model_mass, self.gravity, self.box_model_mass)):
            raise ValueError('model_mass, gravity, box_model_mass must be positive')
        if min(self.beetle1_mass, self.beetle3_mass) <= 0.0:
            raise ValueError('beetle1_mass and beetle3_mass must be positive')

        self.module_model_mass = (
            self.beetle1_mass + self.box_model_mass + self.beetle3_mass)
        if abs(self.module_model_mass - self.model_mass) > 0.01:
            rospy.logwarn('Mass mismatch: model_mass=%.6f vs sum(module masses)=%.6f. '
                          'Check the nominal module masses before interpreting position.',
                          self.model_mass, self.module_model_mass)

        # Original estimate topics: preserved.
        self.i_term_pub = rospy.Publisher('/mass_estimation/i_term_z', Float64, queue_size=20)
        self.i_mass_pub = rospy.Publisher('/mass_estimation/i_delta_mass', Float64, queue_size=20)
        self.i_corrected_pub = rospy.Publisher(
            '/mass_estimation/i_delta_mass_corrected', Float64, queue_size=20)
        self.observer_mass_pub = rospy.Publisher(
            '/mass_estimation/observer_delta_mass', Float64, queue_size=20)

        self.corrected_mass_pub = rospy.Publisher(
            '/mass_estimation/observer_delta_mass_corrected', Float64, queue_size=20)
        self.corrected_total_pub = rospy.Publisher(
            '/mass_estimation/observer_total_mass_corrected', Float64, queue_size=20)

        # XY pair is Float64MultiArray([x_m, y_m]). These are planar estimates.
        self.payload_formation_pub = rospy.Publisher(
            '/mass_estimation/weight_from_formation_xy', Float64MultiArray, queue_size=20)
        self.box_root_formation_pub = rospy.Publisher(
            '/mass_estimation/box_root_from_formation_xy', Float64MultiArray, queue_size=20)
        self.payload_box_pub = rospy.Publisher(
            '/mass_estimation/weight_from_box_xy', Float64MultiArray, queue_size=20)
        self.box_cog_shift_pub = rospy.Publisher(
            '/mass_estimation/box_cog_shift_xy', Float64MultiArray, queue_size=20)

        self.observer_total_mass_pub = rospy.Publisher(
            '/mass_estimation/observer_total_mass', Float64, queue_size=20)
        # The command topic is deliberately nonlatched. These two are DATA only.
        # [event ROS seconds, token, dm, x, y, z, box_shift_x, box_shift_y,
        #  box_shift_z, total model mass]; xyz is expressed in box root axes.
        self.payload_candidate_pub = rospy.Publisher(
            '/mass_estimation/payload_candidate', Float64MultiArray, queue_size=10, latch=True)
        self.applied_payload_pub = rospy.Publisher(
            '/mass_estimation/applied_payload', Float64MultiArray, queue_size=10, latch=True)
        self.position_sample_pub = rospy.Publisher(
            '/mass_estimation/position_sample', Float64MultiArray, queue_size=20)
        self.position_status_pub = rospy.Publisher(
            '/mass_estimation/position_status', Float64MultiArray, queue_size=10, latch=True)
        self.saved_candidate = None
        self.saved_applied = None
        self.observer_thrust_source = select_observer_thrust_source()
        # Subtract bias in box-root axes, then scale about the corrected zero.
        self.bias_xy = tuple(float(rospy.get_param('~box_bias_' + a, 0.0)) for a in 'xy')
        self.gain_xy = tuple(float(rospy.get_param('~box_gain_' + a, 1.0)) for a in 'xy')
        if not (all(math.isfinite(v) and abs(v) <= 0.15 for v in self.bias_xy)
                and all(0.5 <= v <= 2 for v in self.gain_xy)
                and all(math.isfinite(v) for v in (self.tau_x_baseline, self.tau_y_baseline))):
            raise ValueError('Invalid box bias [m], gain or torque baseline [Nm]')
        self.raw_box_pub = rospy.Publisher('/mass_estimation/weight_from_box_before_xy_calibration',
                                           Float64MultiArray, queue_size=10)
        self.observer_modules = []
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Only one input producer may publish to the existing C++ topic.
        if self.observer_thrust_source == 'pc_spinal':
            self.observer_modules = start_integrated_pc_spinal_bridge()
        elif self.observer_thrust_source == 'pc_spinal_measured':
            self.observer_modules = start_integrated_pc_spinal_bridge(measured=True)
        elif self.observer_thrust_source == 'pwm':
            self.observer_modules = start_integrated_pwm_bridge()
        else:
            self.observer_modules = []
        self.setup_online_payload()
        from std_msgs.msg import String
        self.thrust_source_pub = rospy.Publisher(
            '/mass_estimation/observer_thrust_source', String, queue_size=1, latch=True)
        self.thrust_source_pub.publish(String(data=self.observer_thrust_source))
        self.mode_pub = rospy.Publisher('/mass_estimation/experiment_mode', String,
                                        queue_size=1, latch=True)
        self.mode_pub.publish(String(data='simulation' if rospy.get_param('/use_sim_time', False)
                                     else 'hardware'))
        rospy.loginfo('Observer thrust source: %s', self.observer_thrust_source)
        self.pid_sub = rospy.Subscriber(PID_TOPIC, PoseControlPid, self.on_pid, queue_size=10)
        self.model_sub = rospy.Subscriber(
            MODEL_TOPIC, Float32MultiArray, self.on_model, queue_size=1)
        self.observer_sub = rospy.Subscriber(
            WRENCH_TOPIC, WrenchStamped, self.on_observer, queue_size=1)
        rospy.loginfo('Direct wrench: %s; corrected dm = -Fz/g - (%+.6f kg)',
                      WRENCH_TOPIC, self.mass_bias)
        self.record_timer = rospy.Timer(rospy.Duration(1.0), self.republish_payload_record)
        rospy.loginfo('Mass + payload position estimator: model_mass=%.6f kg, '
                      'box_model_mass=%.3f kg, i_baseline=%.6f',
                      self.model_mass, self.box_model_mass, self.i_baseline)
        rospy.loginfo('Position reference frame: %s; controller model CoG used directly',
                      self.leader_frame)


    def payload_record(self, req, event_time):
        dm, x, y, z = req[3:7]
        frac = dm / (self.box_model_mass + dm)
        return [event_time, req[1], dm, x, y, z,
                frac*x, frac*y, frac*z, self.model_mass + dm]

    def republish_payload_record(self, _event):
        # Repeat historical records for rosbag, without issuing any new command.
        with self.online_lock:
            candidate = self.saved_candidate
            applied = self.saved_applied
        if candidate is not None:
            self.payload_candidate_pub.publish(Float64MultiArray(data=candidate))
        if applied is not None:
            self.applied_payload_pub.publish(Float64MultiArray(data=applied))

    def position_status(self, code, now):
        # 0=valid; 1=malformed; 2=model changed/residual; 3=model mismatch;
        # 4=torque disabled; 5=nonpositive/small payload; 6=TF missing/stale;
        # 7=invalid CoG or estimate; 8=missing/stale model; 9=stale/wrong-frame wrench.
        if (code != self.last_position_status or now < self.last_position_status_time or
                now - self.last_position_status_time >= 1.0):
            self.position_status_pub.publish(Float64MultiArray(data=[now, float(code)]))
            self.last_position_status = code
            self.last_position_status_time = now
        if code == 0:
            self.last_valid_position_time = now
        elif self.online_enabled:
            with self.online_lock:
                self.preview = None
                self.last_good = -1.0
                self.online_candidate_reason = 'position status %d' % code
                if self.online_request and now < self.online_request[2]:
                    self.cancelled = True
                if self.online_request is None:
                    # Only a brief TF failure may be skipped. Other failures
                    # (invalid mass, model mismatch, etc.) still clear the window.
                    gap = now - self.last_valid_position_time
                    short_tf_gap = (
                        code == 6 and self.last_valid_position_time >= 0.0
                        and 0.0 <= gap <= 0.25)
                    if not short_tf_gap:
                        self.online_samples.clear()

    def setup_online_payload(self):
        prefix = '/beetle1/controller/online_payload_update/'
        get = lambda name, default: rospy.get_param(prefix + name, default)
        self.online_enabled = (get('enabled', False) is True and
                               rospy.get_param('~allow_model_update', False) is True)
        self.last_stamp = -1.0
        self.preview = None
        self.last_good = -1.0
        self.cancelled = False
        self.online_lock = threading.Lock()
        self.online_status = {}
        self.online_samples = collections.deque()
        self.online_ready_since = None
        self.online_request = None
        self.online_phase = 0
        self.online_done = False
        self.online_applied_seen = False
        self.online_status_reason = 'waiting for safety inputs'
        self.online_candidate_reason = 'waiting for stable hover'
        self.online_reset_reason = 'not reset'
        self.online_reset_time = -1.0
        self.online_diag_time = -1.0
        if not self.online_enabled:
            return
        peer = '/beetle3/controller/online_payload_update/'
        calibrated = all(rospy.has_param('~' + k) and
                         type(rospy.get_param('~' + k)) in (float, int)
                         for k in ('mass_bias', 'tau_x_baseline', 'tau_y_baseline'))
        # Leave the observer running even if model updates are inhibited.
        if self.observer_thrust_source == 'pc_spinal_measured':
            calibrated = (calibrated and
                          rospy.get_param('~calibration_source', '') == 'pc_spinal_measured' and
                          rospy.get_param('~calibration_mode', '') == rospy.get_param('~experiment_mode'))
        if not (self.observer_thrust_source in ('pwm', 'pc_spinal_measured') and calibrated and
                rospy.get_param('~calibration_confirmed', False) is True and
                self.require_torque_enabled and self.observer_max_age <= 0.20 and
                rospy.get_param(peer + 'enabled', False) is True and
                rospy.get_param(prefix.rstrip('/')) == rospy.get_param(peer.rstrip('/')) and
                abs(self.module_model_mass - self.model_mass) < 0.01 and
                all(rospy.get_param('/beetle%d/controller/unified_external_wrench_feedback' % i,
                                    True) is False for i in (1, 3)) and
                rospy.get_param('~pwm_simulation', rospy.get_param('/use_sim_time', False))
                == rospy.get_param('/use_sim_time', False)):
            rospy.logerr('Update inhibited: check source/mode, explicit calibration, model, '
                         'module config equality, feedback OFF and simulation mode')
            self.online_enabled = False
            return
        self.online_min = float(get('min_mass', 0.20))
        self.online_max = float(get('max_mass', 0.75))
        self.online_xmax = float(get('max_abs_x', 0.15))
        self.online_ymax = float(get('max_abs_y', 0.15))
        self.online_z = float(get('payload_z', 0.0))
        self.online_ramp = float(get('ramp_seconds', 4.0))
        self.online_steps = int(get('steps', 20))
        self.online_settle = float(get('settle_seconds', 40.0))
        self.online_window = float(get('window_seconds', 10.0))
        self.online_mass_std = float(get('mass_std_max', 0.05))
        self.online_xy_std = float(get('xy_std_max', 0.010))
        self.online_max_fxy = float(get('max_horizontal_force', 2.0))
        self.online_max_tz = float(get('max_yaw_moment', 0.3))
        values = (self.online_min, self.online_max, self.online_xmax, self.online_ymax,
                  self.online_z, self.online_ramp, self.online_settle, self.online_window,
                  self.online_mass_std, self.online_xy_std, self.online_max_fxy, self.online_max_tz)
        if not all(math.isfinite(v) for v in values) or not (
                0 < self.online_min <= self.online_max <= 2.0 and
                0 < self.online_xmax <= 0.15 and 0 < self.online_ymax <= 0.15 and
                abs(self.online_z) <= 0.20 and 4 <= self.online_ramp <= 20 and
                20 <= self.online_steps <= 100 and self.online_settle >= 40 and
                self.online_window >= 10 and min(values[-4:]) > 0):
            rospy.logerr('Online payload disabled: invalid/unsafe config range')
            self.online_enabled = False
            return
        # No latched update message: a stale command must not reapply on restart.
        self.online_pub = rospy.Publisher('/assembly/online_payload_update_v2', Float64MultiArray,
                                          queue_size=10, latch=False)
        self.pose_times = {}
        # Keep the simulation safety pose sources aligned with the existing
        # Gazebo ground-truth estimator. The passive Box has no Odometry:
        # its TF broadcaster already uses Gazebo ModelStates.
        if rospy.get_param('/use_sim_time', False) is True:
            from nav_msgs.msg import Odometry
            from gazebo_msgs.msg import ModelStates
            self.pose_subs = [rospy.Subscriber('/beetle%d/ground_truth' % i, Odometry,
                              self.on_sim_ground_truth, callback_args=i, queue_size=1)
                              for i in (1, 3)]
            self.pose_subs.append(rospy.Subscriber('/gazebo/model_states', ModelStates,
                                                   self.on_sim_box_pose, queue_size=1))
            rospy.loginfo('Online payload pose safety: Gazebo ground_truth (1,3), ModelStates (2)')
        else:
            self.pose_subs = [rospy.Subscriber('/beetle%d/mocap/pose' % i, PoseStamped,
                              self.on_safety_pose, callback_args=i, queue_size=1)
                              for i in (1, 2, 3)]
            rospy.loginfo('Online payload pose safety: all modules from Mocap')
        self.online_subs = [rospy.Subscriber(
            '/beetle%d/unified_control/online_payload_status_v2' % i, Float64MultiArray,
            self.on_online_status, callback_args=i, queue_size=5) for i in (1, 3)]
        from std_msgs.msg import String
        self.online_diag_type = String
        self.online_diag_pub = rospy.Publisher(
            '/mass_estimation/online_update_diagnostic', String, queue_size=1)
        self.approval = rospy.Service('~approve_payload', SetBool, self.approve_payload)
        self.online_timer = rospy.Timer(rospy.Duration(0.10), self.on_online_timer)
        rospy.logwarn('Online payload ENABLED: one positive point payload per controller process')

    def invalidate_safety_pose_locked(self, module_id):
        # Caller holds online_lock. A missing/invalid source breaks continuous
        # readiness, invalidates any candidate and cancels an in-flight update.
        self.pose_times.pop(module_id, None)
        if self.online_ready_since is not None:
            self.online_reset_reason = 'BEETLE%d pose invalid or gap' % module_id
            self.online_reset_time = rospy.Time.now().to_sec()
        self.online_ready_since = None
        self.online_candidate_reason = 'BEETLE%d pose invalid or gap' % module_id
        self.last_good = -1.0
        self.preview = None
        self.online_samples.clear()
        if self.online_request:
            self.cancelled = True

    def record_safety_pose(self, module_id, pose, stamp, check_gap=False):
        p, q = pose.position, pose.orientation
        with self.online_lock:
            if (not all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w, stamp))
                    or not 0.95 < q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1.05
                    or stamp <= 0 or stamp < self.pose_times.get(module_id, 0.)):
                self.invalidate_safety_pose_locked(module_id)
                return
            previous = self.pose_times.get(module_id)
            if check_gap and previous is not None and stamp - previous >= 0.20:
                # Even if the next live sample arrives before the safety timer
                # notices the dropout, do not carry over the stable window.
                self.invalidate_safety_pose_locked(module_id)
            self.pose_times[module_id] = stamp

    def on_safety_pose(self, msg, module_id):
        self.record_safety_pose(module_id, msg.pose, msg.header.stamp.to_sec())

    def on_sim_ground_truth(self, msg, module_id):
        # Odometry has a source stamp (unlike ModelStates). Reject stale or
        # future-dated messages instead of resetting their stamp on receipt.
        stamp = msg.header.stamp.to_sec()
        now = rospy.Time.now().to_sec()
        if not -0.05 <= now - stamp < 0.20:
            with self.online_lock:
                self.invalidate_safety_pose_locked(module_id)
            return
        self.record_safety_pose(module_id, msg.pose.pose, stamp, check_gap=True)

    def on_sim_box_pose(self, msg):
        # ModelStates has no Header. Use receipt ROS/simulation time only for
        # newly received live messages, never a timer or a cached pose. The
        # existing box_geometry() TF age check still applies to estimation.
        stamp = rospy.Time.now().to_sec()
        if len(msg.name) != len(msg.pose) or msg.name.count('beetle2') != 1:
            with self.online_lock:
                self.invalidate_safety_pose_locked(2)
            return
        self.record_safety_pose(2, msg.pose[msg.name.index('beetle2')], stamp,
                                check_gap=True)

    def on_online_status(self, msg, module_id):
        if len(msg.data) != 8 or not all(math.isfinite(v) for v in msg.data):
            return
        with self.online_lock:
            old = self.online_status.get(module_id)
            if old and msg.data[6] <= old[1][6]:
                return
            self.online_status[module_id] = (rospy.Time.now().to_sec(), tuple(msg.data))

    def online_fresh_status(self, now):
        if self.observer_thrust_source == 'pc_spinal_measured':
            if len(self.observer_modules) != 2:
                self.online_status_reason = 'missing PC+Spinal bridges'
                return None
            for module in self.observer_modules:
                if not module.healthy():
                    self.online_status_reason = '%s: PC+Spinal telemetry not healthy' % module.ns
                    return None
        for i in (1, 2, 3):
            if i not in self.pose_times:
                self.online_status_reason = 'BEETLE%d pose missing' % i
                return None
            age = now - self.pose_times[i]
            if not -0.05 <= age < 0.20:
                self.online_status_reason = 'BEETLE%d pose age %.3fs' % (i, age)
                return None
        result = []
        for i in (1, 3):
            entry = self.online_status.get(i)
            if entry is None:
                self.online_status_reason = 'BEETLE%d status missing' % i
                return None
            if not 0 <= now - entry[0] < 0.30 or not -0.05 <= now - entry[1][6] < 0.30:
                self.online_status_reason = 'BEETLE%d status age receipt=%.3fs source=%.3fs' % (
                    i, now - entry[0], now - entry[1][6])
                return None
            result.append(entry[1])
        self.online_status_reason = 'fresh'
        return result

    def publish_online_diagnostic_locked(self, now):
        if 0 <= now - self.online_diag_time < 1.0:
            return
        self.online_diag_time = now
        ready = now - self.online_ready_since if self.online_ready_since is not None else 0.
        span = self.online_samples[-1][0] - self.online_samples[0][0] if self.online_samples else 0.
        age = now - self.saved_candidate[0] if self.saved_candidate is not None else -1.
        text = ('time=%.3f status=%s candidate=%s ready=%.2f/%.2fs '
                'window=%.2f/%.2fs samples=%d candidate_age=%.3fs '
                'last_ready_reset=%.3f %s') % (
                    now, self.online_status_reason, self.online_candidate_reason,
                    ready, self.online_settle, span, self.online_window,
                    len(self.online_samples), age, self.online_reset_time,
                    self.online_reset_reason)
        self.online_diag_pub.publish(self.online_diag_type(data=text))

    def online_sample(self, dm, x, y, wrench, box_cog, box_root, stamp):
        if not self.online_enabled:
            return
        with self.online_lock:
            # Status callbacks also take online_lock. Sampling now before the
            # lock can make a newer received status look future-dated.
            now = rospy.Time.now().to_sec()
            if self.online_done:
                return
            status = self.online_fresh_status(now)
            pending = self.online_request
            if pending and now >= pending[2]:
                return
            tokens = (0, pending[1]) if pending else (0,)
            # This implementation assumes original Box CoG == Box root, as in
            # the checked-in BoxPassiveModel.yaml. Reject other configurations.
            # Recheck the observer stamp after acquiring the lock. Do not
            # extend the freshness of an observation that waited for the lock.
            checks = [
                (-0.05 <= now - stamp <= self.observer_max_age, 'observer age after lock %.3fs' % (now-stamp)),
                (status is not None, self.online_status_reason),
                (status is not None and all(s[0] == 1 and s[1] in tokens and s[3] == 0
                    and abs(s[7] - self.box_model_mass) < 0.001 and abs(s[4] - self.model_mass) < 0.01 for s in status),
                    'controller ready/token/model mismatch'),
                (math.sqrt(sum((a-b)**2 for a,b in zip(box_cog, box_root))) < 0.005, 'Box CoG/root offset'),
                (self.online_min <= dm <= self.online_max, 'payload mass bounds'),
                (abs(x) <= self.online_xmax and abs(y) <= self.online_ymax, 'payload XY bounds'),
                (math.hypot(wrench.force.x, wrench.force.y) <= self.online_max_fxy, 'horizontal force bound'),
                (abs(wrench.torque.z) <= self.online_max_tz, 'yaw moment bound')]
            reason = next((reason for passed, reason in checks if not passed), None)
            good = reason is None
            if pending:
                # Filter individual noisy samples through the same window bounds.
                if not good or any(abs(a-b) > 3*lim for a,b,lim in
                        zip((dm,x,y), pending[3:6], (self.online_mass_std, self.online_xy_std, self.online_xy_std))):
                    self.cancelled = True
                else:
                    self.last_good = now
                return
            self.preview = None
            if not good:
                self.online_candidate_reason = reason
                self.online_samples.clear()
                return
            if self.online_ready_since is None or now - self.online_ready_since < self.online_settle:
                self.online_candidate_reason = 'waiting for continuous ready'
                self.online_samples.clear()
                return
            if self.online_samples and not 0.0 <= now - self.online_samples[-1][0] <= 0.25:
                self.online_samples.clear()
            self.online_samples.append((now, dm, x, y))
            while self.online_samples and now - self.online_samples[0][0] > self.online_window:
                self.online_samples.popleft()
            if len(self.online_samples) < 20 or now - self.online_samples[0][0] < self.online_window - 0.25:
                self.online_candidate_reason = 'collecting stability window'
                return
            cols = list(zip(*self.online_samples))[1:]
            std = [statistics.pstdev(c) for c in cols]
            if std[0] > self.online_mass_std or max(std[1:]) > self.online_xy_std:
                self.online_candidate_reason = 'window std kg/x/y m %.4f %.4f %.4f' % tuple(std)
                return
            # Also reject drift between the first and second half of the window.
            half = len(self.online_samples) // 2
            if any(abs(statistics.mean(c[:half]) - statistics.mean(c[half:])) > lim
                   for c, lim in zip(cols, (self.online_mass_std, self.online_xy_std, self.online_xy_std))):
                self.online_candidate_reason = 'window drift bound'
                return
            mass, px, py = (statistics.mean(c) for c in cols)
            self.last_good = now
            self.online_candidate_reason = 'stable'
            self.preview = (mass, px, py)
            if self.saved_candidate is None or now - self.saved_candidate[0] >= 0.5:
                req = [1., 0., 0., mass, px, py, self.online_z]
                self.saved_candidate = self.payload_record(req, now)
                self.payload_candidate_pub.publish(Float64MultiArray(data=self.saved_candidate))

    def approve_payload(self, command):
        with self.online_lock:
            now = rospy.Time.now().to_sec()
            if not command.data:
                self.cancelled = True
                return SetBoolResponse(True, 'Update inhibited; no rollback of applied increments')
            status = self.online_fresh_status(now)
            if (self.cancelled or self.online_done or self.online_request or not self.preview
                    or not 0 <= now - self.last_good < 0.20 or not status
                    or not all(s[0] == 1 and s[1] == 0 and s[3] == 0 and s[5] == 0 for s in status)):
                return SetBoolResponse(False, 'No fresh stable candidate or update already used: '
                                       'status=%s; candidate=%s; last_ready_reset=%s' %
                                       (self.online_status_reason, self.online_candidate_reason,
                                        self.online_reset_reason))
            # Approve the displayed snapshot only while it still matches the window.
            shown = self.saved_candidate
            if (not shown or not 0 <= now - shown[0] < 0.75 or
                    any(abs(a-b) > tol for a,b,tol in zip(
                        shown[2:5], self.preview, (0.01,0.003,0.003)))):
                return SetBoolResponse(False, 'Candidate changed; inspect updated estimate')
            token = float(rospy.Time.now().to_nsec() // 1000)
            self.online_request = [1., token, now + 3., *shown[2:5], self.online_z,
                                   self.online_ramp, float(self.online_steps)]
            self.online_phase = 1
            self.saved_candidate = self.payload_record(self.online_request, now)
            self.payload_candidate_pub.publish(Float64MultiArray(data=self.saved_candidate))
            return SetBoolResponse(True, 'Preparing token %.0f; check applied_payload' % token)

    def on_online_timer(self, _event):
        with self.online_lock:
            # Read the clock and the status snapshot under the same lock.
            now = rospy.Time.now().to_sec()
            if self.online_done:
                return
            status = self.online_fresh_status(now)
            req = self.online_request
            if req is None:
                if self.cancelled:
                    self.online_done = True
                if status and all(s[0] == 1 and s[1] == 0 and s[3] == 0 for s in status):
                    if self.online_ready_since is None:
                        self.online_ready_since = now
                else:
                    reason = self.online_status_reason if status is None else 'controller not ready'
                    if self.online_ready_since is not None:
                        self.online_reset_reason = reason
                        self.online_reset_time = now
                    self.online_ready_since = None
                    self.online_candidate_reason = reason
                    self.preview = None
                    self.online_samples.clear()
                self.publish_online_diagnostic_locked(now)
                return
            self.publish_online_diagnostic_locked(now)
            token, start = req[1:3]
            deadline = start + self.online_ramp + 5.
            complete = lambda s: (s[1] == token and s[2] == 1 and s[3] == 1 and s[5] == 1
                                  and abs(s[4] - self.model_mass - req[3]) < 0.01
                                  and abs(s[7] - self.box_model_mass - req[3]) < 0.001)
            if status and all(complete(s) for s in status):
                self.online_done = self.online_applied_seen = True
                self.saved_applied = self.payload_record(req, now)
                self.applied_payload_pub.publish(Float64MultiArray(data=self.saved_applied))
                rospy.logwarn('Payload applied by BOTH controllers, token %.0f', token)
                return
            if self.online_phase != 3:
                prepared = status and all(s[1] == token for s in status)
                committed = prepared and all(s[2] == 1 for s in status)
                safe = (status and all(complete(s) or (
                    s[0] == 1 and s[5] == 0 and s[1] in (0, token) and 0 <= s[3] <= 1
                    and abs(s[4] - self.model_mass - s[3]*req[3]) < 0.01
                    and abs(s[7] - self.box_model_mass - s[3]*req[3]) < 0.001)
                    for s in status) and abs(status[0][3]-status[1][3]) <= 0.15)
                if (self.cancelled or not safe or now > deadline or
                        (now < start and not 0 <= now - self.last_good < 0.20) or
                        (self.online_phase >= 2 and not prepared) or
                        (now >= start - 0.5 and not committed) or
                        (now >= start and self.online_phase != 4)):
                    self.online_phase = 3
                    rospy.logerr('Update cancelled or unconfirmed; inspect BOTH model states; '
                                 'partial changes may remain. Land safely.')
                elif now >= start - 0.5:
                    self.online_phase = 4
                elif prepared:
                    self.online_phase = 2
            data = list(req)
            data[0] = float(self.online_phase)
            data.append(now)  # v2: bound transport age of each authorization
            self.online_pub.publish(Float64MultiArray(data=data))
            if self.online_phase == 3 and now >= deadline:
                self.online_done = True

    def on_pid(self, msg):
        try:
            iz = float(msg.z.i_term[0])
        except (AttributeError, IndexError, TypeError, ValueError):
            rospy.logwarn_throttle(5.0, 'Could not read msg.z.i_term[0] from PID topic')
            return
        if not math.isfinite(iz):
            return

        self.i_term_pub.publish(Float64(data=iz))
        self.i_mass_pub.publish(Float64(data=self.current_model_mass * iz / self.gravity))
        self.i_corrected_pub.publish(
            Float64(data=self.current_model_mass * (iz - self.i_baseline) / self.gravity))

    def box_geometry(self, receipt):
        # Resolve the latest available time for BOTH transform paths.
        zero = rospy.Duration(0.0)
        latest_root = self.tf_buffer.lookup_transform(
            self.leader_frame, self.box_root_frame, rospy.Time(0), zero)
        latest_cog = self.tf_buffer.lookup_transform(
            self.leader_frame, self.box_cog_frame, rospy.Time(0), zero)
        if latest_root.header.stamp == rospy.Time():
            raise ValueError('box root TF missing dynamic timestamp')
        stamps = [t.header.stamp for t in (latest_root, latest_cog)
                  if t.header.stamp != rospy.Time()]
        stamp = min(stamps)
        age = (receipt - stamp).to_sec()
        if not -0.05 <= age <= self.tf_max_age:
            raise ValueError('common box TF age %.3f s' % age)
        # Do not mix independently timed root and CoG positions.
        # Nonblocking: if either path is unavailable at the common time,
        # skip this observation rather than fabricate/extrapolate a transform.
        root = self.tf_buffer.lookup_transform(
            self.leader_frame, self.box_root_frame, stamp, zero)
        cog = self.tf_buffer.lookup_transform(
            self.leader_frame, self.box_cog_frame, stamp, zero)
        q = root.transform.rotation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        values = vec3(cog) + vec3(root) + (yaw,)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('nonfinite box TF')
        return vec3(cog), vec3(root), yaw

    @staticmethod
    def publish_xy(pub, x, y):
        pub.publish(Float64MultiArray(data=[x, y]))

    def on_model(self, msg):
        # This message has no header. Cache a single immutable snapshot.
        data = msg.data
        if (len(data) < 10 or not all(math.isfinite(v) for v in data[6:10])
                or data[6] <= 0):
            self.model_snapshot = None
            return
        self.current_model_mass = data[6]
        self.model_snapshot = (rospy.Time.now().to_sec(), data[6], data[7], data[8])

    def on_observer(self, msg):
        receipt = rospy.Time.now()
        now = receipt.to_sec()
        stamp = msg.header.stamp.to_sec()
        if (msg.header.frame_id != 'assembly_cog' or not stamp > 0
                or not -0.05 <= now - stamp <= self.observer_max_age):
            rospy.logwarn_throttle(5.0, 'Invalid observer frame or timestamp')
            self.position_status(9, now)
            return
        if self.online_enabled and stamp <= self.last_stamp:
            self.position_status(9, now)
            return
        self.last_stamp = stamp
        wrench = msg.wrench
        f, tau = wrench.force, wrench.torque
        if not all(math.isfinite(v) for v in (f.x, f.y, f.z, tau.x, tau.y, tau.z)):
            self.position_status(1, now)
            return

        raw_dm = -f.z / self.gravity
        dm = raw_dm - self.mass_bias
        if not math.isfinite(dm):
            self.position_status(1, now)
            return
        self.observer_mass_pub.publish(Float64(data=raw_dm))
        self.corrected_mass_pub.publish(Float64(data=dm))

        model = self.model_snapshot
        if (model is None or not 0 <= now - model[0] <= self.observer_max_age
                or abs(stamp - model[0]) > self.observer_max_age):
            rospy.logwarn_throttle(5.0, 'Waiting for fresh controller model mass and CoG')
            self.position_status(8, now)
            return
        _, reported_model_mass, G_model_x, G_model_y = model
        self.observer_total_mass_pub.publish(Float64(data=reported_model_mass + raw_dm))
        self.corrected_total_pub.publish(Float64(data=reported_model_mass + dm))
        # After committing a new model, dm is a RESIDUAL, not a second payload.
        if self.online_enabled and self.online_request is not None and abs(reported_model_mass - self.model_mass) > 0.01:
            self.position_status(2, now)
            return
        if abs(reported_model_mass - self.model_mass) > 0.01:
            rospy.logwarn_throttle(
                5.0, 'Model-mass mismatch: node=%.5f, controller=%.5f',
                self.model_mass, reported_model_mass)
            self.position_status(3, now)
            return

        # A disabled torque observer normally leaves x/y at zero, which must
        # NOT be interpreted as a valid inferred payload position.
        if self.require_torque_enabled and not rospy.get_param_cached(self.torque_param, False):
            rospy.logwarn_throttle(
                5.0, 'Torque observer is not confirmed enabled (%s). '
                'Set it in the controller config and restart the controller.',
                self.torque_param)
            self.position_status(4, now)
            return

        # This is an added-positive-mass experiment, not removal estimation.
        if dm <= 0.0 or dm < self.min_payload_mass:
            rospy.logwarn_throttle(
                5.0, 'Unmodeled mass %.3f kg is too close to zero for payload-position '
                'division (positive threshold %.3f kg).', dm, self.min_payload_mass)
            self.position_status(5, now)
            return
        if self.box_model_mass + dm <= 0.0 or reported_model_mass + dm <= 0.0:
            self.position_status(5, now)
            return

        # The moment and force share the same observer timestamp and origin.
        tau_x_corrected = tau.x - self.tau_x_baseline
        tau_y_corrected = tau.y - self.tau_y_baseline

        # 追加したおもりの位置を推定
        weight_G_x = tau_y_corrected / (dm * self.gravity)
        weight_G_y = -tau_x_corrected / (dm * self.gravity)

        try:
            box_cog, box_root, yaw = self.box_geometry(receipt)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException, ValueError) as exc:
            rospy.logwarn_throttle(5.0, 'Unable to compute box-relative CoM: %s', str(exc))
            self.position_status(6, now)
            return

        # Actual box root position in nominal assembly CoG coordinates.
        box_G_x = box_root[0] - G_model_x
        box_G_y = box_root[1] - G_model_y

        # Payload location in BOX ROOT coordinates; estimated from gravity moments.
        # 箱原点を基準としたリーダー座標軸上の位置
        dx = weight_G_x - box_G_x
        dy = weight_G_y - box_G_y

        c = math.cos(yaw)
        s = math.sin(yaw)

        # リーダー座標軸から箱座標軸へ回転
        weight_box_x =  c * dx + s * dy
        weight_box_y = -s * dx + c * dy

        self.publish_xy(self.raw_box_pub, weight_box_x, weight_box_y)
        weight_box_x = (weight_box_x - self.bias_xy[0]) * self.gain_xy[0]
        weight_box_y = (weight_box_y - self.bias_xy[1]) * self.gain_xy[1]
        # Keep the two reported positions consistent after calibration.
        weight_G_x = box_G_x + c * weight_box_x - s * weight_box_y
        weight_G_y = box_G_y + s * weight_box_x + c * weight_box_y

        # SDF assumption: nominal 1.5 kg box CoG is at box/root (inertial pose=0).
        fraction = dm / (self.box_model_mass + dm)
        box_shift_x = fraction * weight_box_x
        box_shift_y = fraction * weight_box_y

        if not all(math.isfinite(x) for x in (
                weight_box_x, weight_box_y, box_shift_x, box_shift_y)):
            self.position_status(7, now)
            return

        self.publish_xy(self.payload_formation_pub, weight_G_x, weight_G_y)
        self.publish_xy(self.box_root_formation_pub, box_G_x, box_G_y)
        self.publish_xy(self.payload_box_pub, weight_box_x, weight_box_y)
        self.publish_xy(self.box_cog_shift_pub, box_shift_x, box_shift_y)
        self.position_status(0, now)
        # Record the source timestamp, not the subscriber receipt time.
        if stamp < self.last_position_sample_time or stamp - self.last_position_sample_time >= 0.10:
            self.position_sample_pub.publish(Float64MultiArray(data=[
                stamp, dm, weight_box_x, weight_box_y, box_shift_x, box_shift_y]))
            self.last_position_sample_time = stamp
        self.online_sample(dm, weight_box_x, weight_box_y, wrench, box_cog, box_root, stamp)

        rospy.loginfo_throttle(
            2.0, 'dm=%+.3f kg | weight/G_model=(%+.2f,%+.2f) mm | '
            'box_root/G_model=(%+.2f,%+.2f) mm | '
            'weight/box=(%+.2f,%+.2f) mm | '
            'delta_box_CoG=(%+.2f,%+.2f) mm',
            dm, weight_G_x*1000, weight_G_y*1000,
            box_G_x*1000, box_G_y*1000,
            weight_box_x*1000, weight_box_y*1000,
            box_shift_x*1000, box_shift_y*1000)


if __name__ == '__main__':
    rospy.init_node('mass_estimation_i_vs_observer')
    MassEstimationNode()
    rospy.spin()
