#!/usr/bin/env python3
"""Print bias estimates from explicitly selected unloaded hover bags. No ROS writes."""
import argparse
import math
import statistics as stats

MODE = '/mass_estimation/experiment_mode'
UPDATE = '/assembly/online_payload_update_v2'
SOURCE = '/mass_estimation/observer_thrust_source'
WRENCH = '/assemble/formation_observer/est_ext_wrench'
STATES = ['/beetle%d/flight_state' % i for i in (1, 3)]
APPLIED = '/mass_estimation/applied_payload'


def measure(records, g, expected="pwm", mode=None):
    modes = set()
    source = set()
    states = {}
    since = None
    windows = []
    for topic, msg, time in records:
        t = time.to_sec()
        if topic in (APPLIED, UPDATE):
            raise ValueError('bag contains a model update')
        if topic == MODE:
            modes.add(msg.data)
        if topic == SOURCE:
            source.add(msg.data)
        if topic in STATES:
            states[topic] = (msg.data, t)
        hover = all(k in states and states[k][0] == 5 and 0 <= t-states[k][1] <= .5
                    for k in STATES)
        if not hover:
            since = None
            continue
        if since is None:
            since = t
            windows.append([])
        if topic != WRENCH or t-since < 40.:
            continue
        w = msg.wrench
        val = (-w.force.z/g, w.torque.x, w.torque.y)
        stamp = msg.header.stamp.to_sec()
        if (msg.header.frame_id != 'assembly_cog' or not -.05 <= t-stamp <= .20
                or not all(map(math.isfinite,val)) or not math.hypot(w.force.x,w.force.y) <= 2.
                or not abs(w.torque.z) <= .30):
            windows[-1].clear()
            continue
        a = windows[-1]
        if a and not 0 < stamp-a[-1][0] <= .25:
            a.clear()
        a.append((stamp,*val))
    if source != {expected} or expected not in ('pwm','pc_spinal_measured'):
        raise ValueError('missing, mixed or incorrect source')
    if expected == 'pc_spinal_measured' and mode not in ('simulation','hardware'):
        raise ValueError('specify --mode for PC+Spinal')
    if mode and modes != {mode}:
        raise ValueError('missing, mixed or incorrect experiment mode')
    usable = [w for w in windows if w and w[-1][0]-w[0][0] >= 10.]
    if len(usable) != 1:
        raise ValueError('need exactly one usable unloaded hover (40 s settle + 10 s data)')
    w = usable[0]
    cols = list(zip(*(r for r in w if r[0] >= w[-1][0]-10.)))[1:]
    return [stats.mean(c) for c in cols], [stats.pstdev(c) for c in cols]


def main():
    import rosbag
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gravity',type=float,default=9.797)
    ap.add_argument('--unloaded',nargs='+',required=True)
    ap.add_argument('--source',choices=['pwm','pc_spinal_measured'],default='pwm')
    ap.add_argument('--mode',choices=['simulation','hardware'])
    args = ap.parse_args()
    if not 9. < args.gravity < 11.:
        ap.error('check gravity')
    values = []
    for path in args.unloaded:
        with rosbag.Bag(path) as bag:
            means, sd = measure(bag.read_messages(topics=STATES+[SOURCE,WRENCH,APPLIED,MODE,UPDATE]),
                                args.gravity,args.source,args.mode)
        print('#',path,'mean',means,'std',sd)
        values.append(means)
    for key,col in zip(('mass_bias','tau_x_baseline','tau_y_baseline'),zip(*values)):
        print('%s: %.8f' % (key,stats.mean(col)))
    print('calibration_source:',args.source)
    if args.mode:
        print('calibration_mode:',args.mode)
    print('calibration_confirmed: false  # inspect scatter, units and setup first')


if __name__ == '__main__':
    main()
