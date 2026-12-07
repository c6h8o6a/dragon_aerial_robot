#!/usr/bin/env python3
"""BEETLE 1+passive 2+3: identical PWM inversion in simulation and real flight.
No MCU changes. Publishes [N, rad] pairs to /beetleX/pwm_observer_thrust.
Run before takeoff; only calibrated SQRT_MODE, 4 physical single rotors.
"""
import math
import threading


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


def main():
    import rospy
    from spinal.msg import Pwms
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32, Float32MultiArray

    rospy.init_node('pwm_observer_bridge')
    sim = bool(rospy.get_param('/use_sim_time', False))
    angle_age = float(rospy.get_param('~angle_max_age', 0.20))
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
                self.voltage = (rospy.Time.now(), float(msg.data))

        def on_sim_voltage(self, msg):
            now = rospy.Time.now()
            with self.lock:
                if self.voltage is None or abs(self.voltage[1] - float(msg.data)) > 1e-6:
                    self.sim_change = now
                self.voltage = (now, float(msg.data))

        def on_joint(self, msg):
            names = dict(zip(msg.name, msg.position))
            a = [names.get('gimbal%d' % i, math.nan) for i in range(1, 5)]
            if not all(math.isfinite(x) for x in a):
                return  # partial unrelated JointState, previous valid sample ages out
            now = rospy.Time.now()
            stamp = msg.header.stamp if msg.header.stamp != rospy.Time() else now
            with self.lock:
                self.angle = (stamp, a)

        def on_pwm(self, msg):
            now = rospy.Time.now()
            with self.lock:
                a, v, change = self.angle, self.voltage, self.sim_change
            result = []
            try:
                if a is None or v is None or not 0 <= (now-a[0]).to_sec() <= angle_age:
                    raise ValueError('stale/missing measured joints or voltage')
                if sim:
                    # Spinal recomputes its voltage factor every 500 ms.
                    if change is None or (now-change).to_sec() < 0.65:
                        raise ValueError('simulation voltage settling')
                elif not 0 <= (now-v[0]).to_sec() <= voltage_age:
                    raise ValueError('stale battery voltage')
                result = reconstruct(list(msg.motor_value), a[1], v[1], self.refs,
                                     self.min_us, self.max_us, self.min_thrust)
            except (ValueError, TypeError, KeyError, ZeroDivisionError) as e:
                rospy.logwarn_throttle(2.0, self.ns + ': ' + str(e))
            self.pub.publish(Float32MultiArray(data=result))

    modules = [Module(i) for i in (1, 3)]
    rospy.loginfo('PWM observer bridge active: %s, measured joint angles, no MCU changes', 'Gazebo' if sim else 'real')
    rospy.spin()


if __name__ == '__main__':
    main()
