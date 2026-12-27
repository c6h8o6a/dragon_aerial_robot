"""ROS-free tests. Run directly with Python 3, not against a live ROS master."""
import sys
import math
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock, patch
from pathlib import Path
import importlib.util

path = Path(__file__).resolve().parents[1] / 'script/mass_estimation_node.py'
spec = importlib.util.spec_from_file_location('measured_payload', path)
mod = importlib.util.module_from_spec(spec)
names = ['rospy','tf2_ros','tf.transformations','std_srvs.srv','geometry_msgs.msg',
         'aerial_robot_msgs.msg','std_msgs.msg']
with patch.dict(sys.modules, {n:MagicMock() for n in names}):
    spec.loader.exec_module(mod)
mod.Float64 = mod.Float64MultiArray = Obj
mod.SetBoolResponse = lambda ok, msg: Obj(success=ok, message=msg)
mod.start_integrated_pwm_bridge = lambda: []
ros = mod.rospy

class TestPayload(unittest.TestCase):
    def setUp(self):
        stub = patch.dict(sys.modules, {"std_msgs.msg": MagicMock(), "gazebo_msgs.msg": MagicMock(), "nav_msgs.msg": MagicMock()})
        stub.start()
        self.addCleanup(stub.stop)
        self.now = 100.
        ros.Time.now.side_effect = lambda: Obj(to_sec=lambda:self.now, to_nsec=lambda:int(self.now*1e9))
        self.params = {'~allow_model_update':True,'~observer_thrust_source':'pwm',
                       '~mass_bias':0.4,'~tau_x_baseline':0.1,'~tau_y_baseline':0.2,
                       '~calibration_confirmed':True,'~gravity':10.,'~box_bias_x':0.005,
                       '~box_gain_x':1.2}
        for i in (1,3):
            p = '/beetle%d/controller/' % i
            self.params.update({p+'online_payload_update':{'enabled':True},
                                p+'online_payload_update/enabled':True,
                                p+'spinal_observer_input':True,
                                p+'unified_external_wrench_feedback':False})
        ros.has_param.side_effect = self.params.__contains__
        ros.get_param.side_effect = self.params.get
        ros.get_param_cached.return_value = True
        ros.Publisher.side_effect = lambda *a, **kw: MagicMock()
        self.n = mod.MassEstimationNode()
        self.n.box_geometry = lambda _: ((0.,0.,0.),(0.,0.,0.),math.pi)
        self.w = Obj(force=Obj(x=0.,y=0.,z=-9.),torque=Obj(x=.2,y=.0,z=0.))
        self.cmd = Obj(data=True)
        self.assertTrue(self.n.online_enabled)

    def pose(self):
        return Obj(position=Obj(x=0., y=0., z=.8),
                   orientation=Obj(x=0., y=0., z=0., w=1.))

    def ground_truth(self, stamp=None):
        stamp = self.now if stamp is None else stamp
        return Obj(header=Obj(stamp=Obj(to_sec=lambda:stamp)),
                   pose=Obj(pose=self.pose()))

    def safety_poses(self, include_box=True, missing_robot=None):
        sim = self.params.get('/use_sim_time', False)
        ids = (1, 3) if sim else (1, 2, 3)
        for i in ids:
            if (i == 2 and not include_box) or i == missing_robot:
                continue
            if sim:
                self.n.on_sim_ground_truth(self.ground_truth(), i)
            else:
                self.n.on_safety_pose(Obj(header=Obj(stamp=ros.Time.now()),
                                          pose=self.pose()), i)
        if sim and include_box:
            self.n.on_sim_box_pose(Obj(name=['ground_plane', 'beetle2'],
                                       pose=[self.pose(), self.pose()]))

    def status(self, token=0, ack=0, fraction=0, include_box=True, missing_robot=None):
        self.safety_poses(include_box, missing_robot)
        for i in (1,3):
            done = int(fraction == 1)
            self.n.on_online_status(Obj(data=[1-done,token,ack,fraction,8+.5*fraction,
                                             done,self.now,1.5+.5*fraction]),i)

    def sample(self):
        self.n.on_model(Obj(data=[0]*6+[8.,0.,0.,0.]))
        self.n.on_observer(Obj(header=Obj(stamp=ros.Time.now(),frame_id='assembly_cog'),wrench=self.w))

    def stable(self):
        for i in range(511):
            self.now = 100+i/10
            self.status()
            self.n.on_online_timer(None)
            self.sample()
        self.assertIsNotNone(self.n.preview)
        self.n.online_pub.publish.assert_not_called()

    def test_timer_reads_clock_inside_status_lock(self):
        self.status()
        self.n.on_online_timer(None)
        ready_since = self.n.online_ready_since
        self.assertIsNotNone(ready_since)
        self.now += .10
        self.status()
        ctx = self
        lock = self.n.online_lock

        class StatusArrivesBeforeLock:
            def __enter__(self):
                lock.acquire()
                ctx.now += .01
                for i, (_, status) in ctx.n.online_status.items():
                    ctx.n.online_status[i] = (ctx.now, status)
            def __exit__(self, *exc):
                lock.release()

        # Reproduce a status callback winning the lock after the timer
        # starts. A clock read taken before lock acquisition is stale.
        with patch.object(self.n, 'online_lock', StatusArrivesBeforeLock()):
            self.n.on_online_timer(None)
        self.assertEqual(self.n.online_ready_since, ready_since)

    def test_diagnostic_identifies_missing_pose(self):
        self.status()
        self.n.on_online_timer(None)
        del self.n.pose_times[2]
        self.now += .1
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_reset_reason, 'BEETLE2 pose missing')
        self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_bias_and_axes(self):
        self.sample()
        v=self.n.position_sample_pub.publish.call_args[0][0].data
        for a,b in zip(v[1:],[.5,.042,.02,.0105,.005]):
            self.assertAlmostEqual(a,b)

    def test_inhibit(self):
        for k in ('~calibration_confirmed','~allow_model_update','~mass_bias','~tau_y_baseline',
                  '/beetle3/controller/unified_external_wrench_feedback'):
            v=self.params.pop(k)
            self.assertFalse(mod.MassEstimationNode().online_enabled)
            self.params[k]=v
        self.params['~observer_thrust_source']='pc_spinal'
        with self.assertRaises(RuntimeError):
            mod.MassEstimationNode()

    def test_both(self):
        self.stable()
        self.assertTrue(self.n.approve_payload(self.cmd).success)
        token=self.n.online_request[1]
        for j in range(1,72):
            self.now=151+j/10
            self.status(token if j>1 else 0,int(j>2), max(0,min(1,(j-30)/40)))
            if j<30:
                self.sample()
            self.n.on_online_timer(None)
        self.assertTrue(self.n.online_applied_seen)
        self.assertEqual({c[0][0].data[0] for c in self.n.online_pub.publish.call_args_list},{1,2,4})
        self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_missing_ack(self):
        self.stable()
        self.n.approve_payload(self.cmd)
        self.now+=2.6
        self.status(self.n.online_request[1])
        self.sample()
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase,3)

    def test_stale(self):
        self.stable()
        self.n.approve_payload(self.cmd)
        self.now+=.24
        self.status()
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase,3)

    def test_disarm(self):
        self.stable()
        self.n.approve_payload(Obj(data=False))
        self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_invalid_and_duplicate(self):
        self.stable()
        self.sample()
        self.assertFalse(self.n.approve_payload(self.cmd).success)
        self.now+=.1
        self.w.torque.x=float('nan')
        self.sample()
        self.assertEqual(len(self.n.online_samples),0)

    def test_box_mocap_dropout(self):
        self.stable()
        self.n.approve_payload(self.cmd)
        del self.n.pose_times[2]
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase,3)

    def test_outlier(self):
        self.stable()
        self.n.approve_payload(self.cmd)
        self.now+=.1
        self.status()
        self.w.force.z=-100.
        self.sample()
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase,3)

if __name__=='__main__':
    unittest.main()
