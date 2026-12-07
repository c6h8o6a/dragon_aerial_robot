#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 1: estimate added payload mass, location, and box CoM shift.

Read-only by default. Optional YAML-gated one-shot payload model update.

The formation controller publishes model_error_estimate as:
  data[0] = unmodeled mass dm = -F_ext_z/g                   [kg]
  data[1] = formation CoM shift dx = tau_ext_y/(M_true*g)   [m]
  data[2] = formation CoM shift dy = -tau_ext_x/(M_true*g)  [m]
  data[6] = modeled formation mass M_model                  [kg]

Those formulas assume a near-level, quiet hover and gravity-dominated residuals.
The unknown payload position in the *modeled formation CoG* frame is:
  r_payload/G_model_xy = (M_model + dm)/dm * [dx, dy].

We recover the modeled formation CoG from the nominal mass-weighted module
CoG TF positions, then subtract the box root position. The SDF supplied by the
user puts the nominal 1.5-kg box CoG at box/root, so:
  r_payload/box_root_xy = r_payload/G_model_xy - r_box_root/G_model_xy
  delta_box_CoG_xy = dm/(box_model_mass + dm) * r_payload/box_root_xy

All published XY values are in metres, approximately along the leader virtual
CoG axes. Z position is NOT inferred from level-hover gravity moments.
"""

import math
import collections
import statistics
import threading
from tf.transformations import euler_from_quaternion
import rospy
import rostopic
import tf2_ros
from std_msgs.msg import Float64, Float64MultiArray

PID_TOPIC = '/assemble/debug/pose/pid'
OBSERVER_TOPIC = '/beetle1/unified_control/model_error_estimate'


def vec3(transform):
    t = transform.transform.translation
    return (t.x, t.y, t.z)


class MassEstimationNode:
    def __init__(self):
        self.model_mass = float(rospy.get_param('~model_mass', 8.882586))
        self.gravity = float(rospy.get_param('~gravity', 9.797))
        self.i_baseline = float(rospy.get_param('~i_baseline', 0.0))
        self.box_model_mass = float(rospy.get_param('~box_model_mass', 1.5))
        self.beetle1_mass = float(rospy.get_param('~beetle1_mass', 3.6912934))
        self.beetle3_mass = float(rospy.get_param('~beetle3_mass', 3.6912934))
        self.min_payload_mass = float(rospy.get_param('~min_payload_mass', 0.20))
        self.tf_timeout = float(rospy.get_param('~tf_timeout', 0.20))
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

        if self.model_mass <= 0.0 or self.gravity <= 0.0 or self.box_model_mass <= 0.0:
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
        self.setup_online_payload()
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Retain runtime resolution of the project's custom PID message.
        pid_class, _, _ = rostopic.get_topic_class(PID_TOPIC, blocking=True)
        observer_class, _, _ = rostopic.get_topic_class(OBSERVER_TOPIC, blocking=True)
        if pid_class is None or observer_class is None:
            raise RuntimeError('Required ROS topics are not available')

        rospy.Subscriber(PID_TOPIC, pid_class, self.on_pid, queue_size=100)
        rospy.Subscriber(OBSERVER_TOPIC, observer_class, self.on_observer, queue_size=100)
        rospy.loginfo('Mass + payload position estimator: model_mass=%.6f kg, '
                      'box_model_mass=%.3f kg, i_baseline=%.6f',
                      self.model_mass, self.box_model_mass, self.i_baseline)
        rospy.loginfo('Position reference frame: %s (nominal formation CoG reconstructed '
                      'from module CoG TF and nominal masses)', self.leader_frame)


    def setup_online_payload(self):
        prefix = '/beetle1/controller/online_payload_update/'
        get = lambda name, default: rospy.get_param(prefix + name, default)
        self.online_enabled = bool(get('enabled', False))
        self.online_lock = threading.Lock()
        self.online_status = {}
        self.online_samples = collections.deque()
        self.online_ready_since = None
        self.online_request = None
        self.online_phase = 0
        self.online_done = False
        self.online_applied_seen = False
        if not self.online_enabled:
            return
        if not rospy.get_param('/beetle3/controller/online_payload_update/enabled', False):
            rospy.logerr('Online payload disabled: beetle3 YAML is not enabled')
            self.online_enabled = False
            return
        if not all(math.isfinite(v) for v in (self.tau_x_baseline, self.tau_y_baseline)) or (
                get('require_explicit_torque_bias', True) and not all(
                rospy.has_param(k) for k in ('~tau_x_baseline', '~tau_y_baseline'))):
            rospy.logerr('Online payload requires explicit calibrated ~tau_x_baseline and ~tau_y_baseline')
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
        self.online_pub = rospy.Publisher('/assembly/online_payload_update', Float64MultiArray,
                                          queue_size=10, latch=False)
        self.online_subs = [rospy.Subscriber(
            '/beetle%d/unified_control/online_payload_status' % i, Float64MultiArray,
            self.on_online_status, callback_args=i, queue_size=5) for i in (1, 3)]
        self.online_timer = rospy.Timer(rospy.Duration(0.10), self.on_online_timer)
        rospy.logwarn('Online payload ENABLED: one positive point payload per controller process')

    def on_online_status(self, msg, module_id):
        if len(msg.data) != 6 or not all(math.isfinite(v) for v in msg.data):
            return
        with self.online_lock:
            self.online_status[module_id] = (rospy.Time.now().to_sec(), tuple(msg.data))

    def online_fresh_status(self, now):
        result = []
        for i in (1, 3):
            entry = self.online_status.get(i)
            if entry is None or not 0 <= now - entry[0] < 0.5:
                return None
            result.append(entry[1])
        return result

    def online_sample(self, dm, x, y, raw, box_cog, box_root):
        if not self.online_enabled or len(raw) < 10:
            return
        now = rospy.Time.now().to_sec()
        with self.online_lock:
            if self.online_done or self.online_request is not None:
                return
            status = self.online_fresh_status(now)
            # This implementation assumes original Box CoG == Box root, as in
            # the checked-in BoxPassiveModel.yaml. Reject other configurations.
            good = (status is not None and all(s[0] == 1 and s[1] == 0 and s[3] == 0
                    and abs(s[4] - self.model_mass) < 0.01 for s in status) and
                    math.sqrt(sum((a-b)**2 for a,b in zip(box_cog, box_root))) < 0.005 and
                    self.online_min <= dm <= self.online_max and
                    abs(x) <= self.online_xmax and abs(y) <= self.online_ymax and
                    math.hypot(float(raw[3]), float(raw[4])) <= self.online_max_fxy and
                    abs(float(raw[5])) <= self.online_max_tz)
            if not good:
                self.online_samples.clear()
                return
            if self.online_ready_since is None or now - self.online_ready_since < self.online_settle:
                self.online_samples.clear()
                return
            if self.online_samples and now - self.online_samples[-1][0] > 0.5:
                self.online_samples.clear()
            self.online_samples.append((now, dm, x, y))
            while self.online_samples and now - self.online_samples[0][0] > self.online_window:
                self.online_samples.popleft()
            if len(self.online_samples) < 20 or now - self.online_samples[0][0] < self.online_window - 0.25:
                return
            cols = list(zip(*self.online_samples))[1:]
            std = [statistics.pstdev(c) for c in cols]
            if std[0] > self.online_mass_std or max(std[1:]) > self.online_xy_std:
                return
            # Also reject drift between the first and second half of the window.
            half = len(self.online_samples) // 2
            if any(abs(statistics.mean(c[:half]) - statistics.mean(c[half:])) > lim
                   for c, lim in zip(cols, (self.online_mass_std, self.online_xy_std, self.online_xy_std))):
                return
            mass, px, py = (statistics.mean(c) for c in cols)
            token = float(rospy.Time.now().to_nsec() // 1000)
            start = now + 3.0
            self.online_request = [1.0, token, start, mass, px, py, self.online_z,
                                   self.online_ramp, float(self.online_steps)]
            self.online_phase = 1
            rospy.logwarn('Online payload converged: dm=%.4f kg, Box xy=(%.4f, %.4f) m; preparing both modules', mass, px, py)

    def on_online_timer(self, _event):
        now = rospy.Time.now().to_sec()
        with self.online_lock:
            if self.online_done:
                return
            status = self.online_fresh_status(now)
            if self.online_request is None:
                if status is not None and all(s[0] == 1 and s[1] == 0 and s[3] == 0 for s in status):
                    if self.online_ready_since is None:
                        self.online_ready_since = now
                else:
                    self.online_ready_since = None
                    self.online_samples.clear()
                return
            req = self.online_request
            token, start = req[1:3]
            both_prepared = status is not None and all(s[1] == token and s[0] == 1 for s in status)
            both_committed = status is not None and all(s[1] == token and s[2] == 1 for s in status)
            if self.online_phase in (1, 2):
                if now >= start - 0.5:
                    if both_committed and both_prepared:
                        self.online_phase = 4
                        rospy.logwarn('Online payload: both commit ACKs received; application starts at %.3f', start)
                    else:
                        self.online_phase = 3
                        rospy.logerr('Online payload: no matching ACKs; sending cancellation')
                elif self.online_phase == 1 and both_prepared:
                    self.online_phase = 2
                elif self.online_phase == 2 and not both_prepared:
                    self.online_phase = 3
            if self.online_phase in (1, 2, 3):
                data = list(req)
                data[0] = float(self.online_phase)
                self.online_pub.publish(Float64MultiArray(data=data))
                if self.online_phase == 3 and now >= start:
                    self.online_done = True
                return
            if self.online_phase == 4:
                # Acknowledgements reduce, but cannot eliminate, distributed
                # commit failure. Never try a second automatic model update.
                if status is not None and all(s[1] == token and s[3] >= 1.0 and s[5] == 1
                                               and abs(s[4] - self.model_mass - req[3]) < 0.01 for s in status):
                    self.online_done = True
                    self.online_applied_seen = True
                    rospy.logwarn('Online payload applied on BOTH modules: total mass %.4f kg', self.model_mass + req[3])
                elif now > start + self.online_ramp + 5.0:
                    self.online_done = True
                    rospy.logerr('Online payload transition not confirmed on both modules; land and inspect status')

    def on_pid(self, msg):
        try:
            iz = float(msg.z.i_term[0])
        except (AttributeError, IndexError, TypeError, ValueError):
            rospy.logwarn_throttle(5.0, 'Could not read msg.z.i_term[0] from PID topic')
            return
        if not math.isfinite(iz):
            return

        self.i_term_pub.publish(Float64(data=iz))
        self.i_mass_pub.publish(Float64(data=self.model_mass * iz / self.gravity))
        self.i_corrected_pub.publish(
            Float64(data=self.model_mass * (iz - self.i_baseline) / self.gravity))

    def pos(self, source_frame):
        t = self.tf_buffer.lookup_transform(
            self.leader_frame, source_frame,
            rospy.Time(0), rospy.Duration(self.tf_timeout))
        return vec3(t)

    def box_yaw(self):
        t = self.tf_buffer.lookup_transform(
            self.leader_frame,
            self.box_root_frame,
            rospy.Time(0),
            rospy.Duration(self.tf_timeout))
        
        q = t.transform.rotation
        _, _, yaw = euler_from_quaternion(
            [q.x, q.y, q.z, q.w])
        
        return yaw

    @staticmethod
    def publish_xy(pub, x, y):
        pub.publish(Float64MultiArray(data=[x, y]))

    def on_observer(self, msg):
        try:
            dm = float(msg.data[0])
            dx_form = float(msg.data[1])
            dy_form = float(msg.data[2])
            reported_model_mass = float(msg.data[6])
        except (AttributeError, IndexError, TypeError, ValueError):
            rospy.logwarn_throttle(5.0, 'Unexpected model_error_estimate layout')
            return
        if not all(math.isfinite(x) for x in (dm, dx_form, dy_form, reported_model_mass)):
            return
        self.observer_mass_pub.publish(Float64(data=dm))
        self.observer_total_mass_pub.publish(Float64(data=reported_model_mass + dm))
        # After committing a new model, dm is a RESIDUAL, not a second payload.
        if self.online_enabled and self.online_request is not None and abs(reported_model_mass - self.model_mass) > 0.01:
            return
        if abs(reported_model_mass - self.model_mass) > 0.01:
            rospy.logwarn_throttle(
                5.0, 'Model-mass mismatch: node=%.5f, controller=%.5f',
                self.model_mass, reported_model_mass)
            return

        # A disabled torque observer normally leaves x/y at zero, which must
        # NOT be interpreted as a valid inferred payload position.
        if self.require_torque_enabled and not rospy.get_param(self.torque_param, False):
            rospy.logwarn_throttle(
                5.0, 'Torque observer is not confirmed enabled (%s). '
                'Set it in the controller config and restart the controller.',
                self.torque_param)
            return

        if abs(dm) < self.min_payload_mass:
            rospy.logwarn_throttle(
                5.0, 'Unmodeled mass %.3f kg is too close to zero for payload-position '
                'division (threshold %.3f kg).', dm, self.min_payload_mass)
            return
        if self.box_model_mass + dm <= 0.0 or reported_model_mass + dm <= 0.0:
            return

        # Formation delta CoM from gravity residual -> added mass location
        # relative to the MODELED formation CoG (not the true shifted CoG).
        total_true_mass = reported_model_mass + dm
        # 結合体オブザーバから推定された外モーメント
        tau_x = -dy_form * total_true_mass * self.gravity
        tau_y =  dx_form * total_true_mass * self.gravity

        # おもりを搭載していない状態での残差を除去
        tau_x_corrected = tau_x - self.tau_x_baseline
        tau_y_corrected = tau_y - self.tau_y_baseline

        # 追加したおもりの位置を推定
        weight_G_x = tau_y_corrected / (dm * self.gravity)
        weight_G_y = -tau_x_corrected / (dm * self.gravity)

        try:
            # All positions are expressed in leader virtual CoG axes.
            # The leader itself is the coordinate origin.
            box_cog = self.pos(self.box_cog_frame)
            beetle3_cog = self.pos(self.follower_frame)
            box_root = self.pos(self.box_root_frame)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(5.0, 'Unable to compute box-relative CoM: %s', str(exc))
            return

        # Original assembly CoG (nominal masses, WITHOUT 1-kg payload).
        if len(msg.data) < 10:
            rospy.logwarn_throttle(5.0, 'Corrected formation CoG unavailable')
            return
        G_model_x = float(msg.data[7])
        G_model_y = float(msg.data[8])

        # Actual box root position in nominal assembly CoG coordinates.
        box_G_x = box_root[0] - G_model_x
        box_G_y = box_root[1] - G_model_y

        # Payload location in BOX ROOT coordinates; estimated from gravity moments.
        # 箱原点を基準としたリーダー座標軸上の位置
        dx = weight_G_x - box_G_x
        dy = weight_G_y - box_G_y

        # 箱とリーダーの相対Yaw角
        try:
            yaw = self.box_yaw()
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return
        
        c = math.cos(yaw)
        s = math.sin(yaw)

        # リーダー座標軸から箱座標軸へ回転
        weight_box_x =  c * dx + s * dy
        weight_box_y = -s * dx + c * dy

        # SDF assumption: nominal 1.5 kg box CoG is at box/root (inertial pose=0).
        fraction = dm / (self.box_model_mass + dm)
        box_shift_x = fraction * weight_box_x
        box_shift_y = fraction * weight_box_y

        if not all(math.isfinite(x) for x in (
                weight_box_x, weight_box_y, box_shift_x, box_shift_y)):
            return

        self.publish_xy(self.payload_formation_pub, weight_G_x, weight_G_y)
        self.publish_xy(self.box_root_formation_pub, box_G_x, box_G_y)
        self.publish_xy(self.payload_box_pub, weight_box_x, weight_box_y)
        self.publish_xy(self.box_cog_shift_pub, box_shift_x, box_shift_y)
        self.online_sample(dm, weight_box_x, weight_box_y, msg.data, box_cog, box_root)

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
