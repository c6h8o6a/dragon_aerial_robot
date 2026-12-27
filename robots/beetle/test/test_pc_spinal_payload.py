"""ROS-free PC+Spinal message simulation. The wrench and controller ACKs are injected."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_measured_payload as base
from test_measured_payload import Obj, mod, ros, unittest, MagicMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"script"))
import measure_payload_bias as bias
from test_measure_payload_bias import records


class Bridge(base.TestPayload):
    mode = 'simulation'

    def setUp(self):
        super().setUp()
        mod.Float32MultiArray = Obj
        mocks = {n: MagicMock() for n in ('rosgraph','sensor_msgs.msg','spinal.msg')}
        mocks['rosgraph'].Master.return_value.getSystemState.return_value=([],[],[])
        stubs=patch.dict(sys.modules,mocks)
        stubs.start()
        self.addCleanup(stubs.stop)
        mono=patch.object(mod.time,'monotonic',lambda:self.now+700.)
        mono.start()
        self.addCleanup(mono.stop)
        self.params.update({'~observer_thrust_source':'pc_spinal_measured',
                            '~experiment_mode':self.mode,'~calibration_mode':self.mode,
                            '~calibration_source':'pc_spinal_measured',
                            '/use_sim_time':self.mode=='simulation'})
        for i in (1,3):
            key='/beetle%d/motor_info'%i
            self.params[key]={'min_pwm':.5,'max_pwm':.85,'min_thrust':2.}
            self.params[key+'/min_thrust']=2.
        ros.Subscriber.reset_mock()
        self.n=mod.MassEstimationNode()
        self.n.box_geometry=lambda _: ((0.,0.,0.),(0.,0.,0.),base.math.pi)
        self.assertTrue(self.n.online_enabled)
        for b in self.n.observer_modules:
            b.on_gain(Obj(motors=[Obj(yaw_d=1000)]))
        self.pid=Obj(motors=[Obj(**{k:0 for k in mod.PC_SPINAL_PID_FIELDS}) for _ in range(8)])
        self.pid.motors[1].roll_p=500

    def angles(self,stamp):
        return Obj(header=Obj(stamp=Obj(to_sec=lambda:stamp)),
                   name=['gimbal2','gimbal3','gimbal1','gimbal4'],
                   position=[.02,.03,.01,.04])

    def telemetry(self):
        for b in self.n.observer_modules:
            b.on_matrix(Obj(rows=[Obj(z=1000)]*8))
            b.on_command(Obj(base_thrust=[0.,10.]*4,angles=[0.,0.,0.]))
            b.on_angles(self.angles(self.now))
            b.on_pulses(Obj(motor_value=[1450]*4+[0]*4))
            b.on_pid(self.pid)

    def status(self,*args,**kwargs):
        self.telemetry()
        super().status(*args,**kwargs)

    def test_safety_pose_source(self):
        topics = {c.args[0] for c in ros.Subscriber.call_args_list}
        if self.mode == 'simulation':
            self.assertIn('/gazebo/model_states', topics)
            for i in (1, 3):
                self.assertIn('/beetle%d/ground_truth' % i, topics)
            for i in (1, 2, 3):
                self.assertNotIn('/beetle%d/mocap/pose' % i, topics)
        else:
            self.assertNotIn('/gazebo/model_states', topics)
            for i in (1, 3):
                self.assertNotIn('/beetle%d/ground_truth' % i, topics)
            for i in (1, 2, 3):
                self.assertIn('/beetle%d/mocap/pose' % i, topics)
        self.status()
        self.assertIsNotNone(self.n.online_fresh_status(self.now))

    def test_sim_ground_truth_stale(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        self.stable()
        self.now += .25
        self.status(missing_robot=3)
        self.assertIsNone(self.n.online_fresh_status(self.now))
        self.n.on_online_timer(None)
        self.assertIsNone(self.n.preview)
        self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_sim_ground_truth_reject_old_or_future_stamp(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        for offset in (-.25, .10):
            self.now += .1
            self.status()
            self.n.on_online_timer(None)
            self.assertIsNotNone(self.n.online_fresh_status(self.now))
            self.n.on_sim_ground_truth(self.ground_truth(self.now + offset), 1)
            self.assertNotIn(1, self.n.pose_times)
            self.assertIsNone(self.n.online_ready_since)
            self.assertIsNone(self.n.online_fresh_status(self.now))

    def test_sim_ground_truth_gap_cancels_approved(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        self.stable()
        self.assertTrue(self.n.approve_payload(self.cmd).success)
        # Keep other data fresh while only BEETLE3 ground truth drops out.
        for _ in range(2):
            self.now += .1
            self.status(missing_robot=3)
        self.now += .1
        self.status()
        self.assertTrue(self.n.cancelled)
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase, 3)

    def test_sim_box_stale(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        self.stable()
        self.now += .25
        self.status(include_box=False)
        self.assertIsNone(self.n.online_fresh_status(self.now))
        self.n.on_online_timer(None)
        self.assertIsNone(self.n.preview)
        self.assertIsNone(self.n.online_ready_since)
        self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_sim_box_invalid(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        invalid_position = self.pose()
        invalid_position.position.z = float('nan')
        invalid_quat = self.pose()
        invalid_quat.orientation.w = 0.
        invalid = [
            Obj(name=['ground_plane'], pose=[self.pose()]),
            Obj(name=['beetle2', 'beetle2'], pose=[self.pose(), self.pose()]),
            Obj(name=['beetle2'], pose=[]),
            Obj(name=['beetle2'], pose=[invalid_position]),
            Obj(name=['beetle2'], pose=[invalid_quat]),
        ]
        for msg in invalid:
            self.now += .1
            self.status()
            self.n.on_online_timer(None)
            self.assertIsNotNone(self.n.online_fresh_status(self.now))
            self.n.on_sim_box_pose(msg)
            self.assertIsNone(self.n.online_fresh_status(self.now))
            self.assertIsNone(self.n.online_ready_since)
            self.assertEqual(len(self.n.online_samples), 0)
            self.assertFalse(self.n.approve_payload(self.cmd).success)

    def test_sim_box_recovery_after_gap_cancels_approved(self):
        if self.mode != 'simulation':
            self.skipTest('Gazebo only')
        self.stable()
        self.assertTrue(self.n.approve_payload(self.cmd).success)
        self.now += .25
        # The Box returns before the timer observes the missing messages.
        # The receive gap must nevertheless invalidate approval.
        self.status()
        self.assertTrue(self.n.cancelled)
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase, 3)

    def test_measured(self):
        self.status()
        for b in self.n.observer_modules:
            self.assertEqual(b.pub.publish.call_args[0][0].data,[10.5,.01,10.,.02,10.,.03,10.,.04])
            self.assertTrue(b.healthy())

    def test_saturated_peer(self):
        self.stable()
        self.assertTrue(self.n.approve_payload(self.cmd).success)
        b=self.n.observer_modules[1]
        b.on_pulses(Obj(motor_value=[1500,1700,1500,1500]))
        b.on_pid(self.pid)
        self.assertEqual(b.pub.publish.call_args[0][0].data,[])
        self.n.on_online_timer(None)
        self.assertEqual(self.n.online_phase,3)

    def test_stale_joint(self):
        self.status()
        b=self.n.observer_modules[0]
        b.on_angles(self.angles(self.now-.5))
        b.on_pid(self.pid)
        self.assertFalse(b.healthy())
        self.assertEqual(b.pub.publish.call_args[0][0].data,[])

    def test_short_pwm_fault(self):
        self.status()
        self.n.observer_modules[0].on_pulses(Obj(motor_value=[1000]*4))
        self.now+=.05
        self.status()
        self.assertIsNone(self.n.online_fresh_status(self.now))

    def test_no_pwm(self):
        self.status()
        b=self.n.observer_modules[0]
        self.now+=.25
        b.on_matrix(Obj(rows=[Obj(z=1000)]*8))
        b.on_command(Obj(base_thrust=[0.,10.]*4,angles=[0.,0.,0.]))
        b.on_angles(self.angles(self.now))
        b.on_pid(self.pid)
        self.assertEqual(b.pub.publish.call_args[0][0].data,[])

    def test_inhibit(self):
        self.params["~calibration_source"]="pc_spinal"
        self.assertFalse(mod.MassEstimationNode().online_enabled)
        self.params["/beetle3/controller/unified_external_wrench_feedback"]=True
        with self.assertRaises(RuntimeError):
            mod.MassEstimationNode()

    def test_mode(self):
        self.params['~calibration_mode']='wrong'
        self.assertFalse(mod.MassEstimationNode().online_enabled)
        self.params['/use_sim_time']=not self.params['/use_sim_time']
        with self.assertRaises(RuntimeError):
            mod.MassEstimationNode()

    def test_calibration(self):
        def events():
            yield bias.MODE,Obj(data=self.mode),ros.Time.now()
            yield from records('pc_spinal_measured')
        self.assertEqual(bias.measure(events(),10,'pc_spinal_measured',self.mode)[0],[.4,-.1,.2])
        with self.assertRaises(ValueError):
            bias.measure(events(),10,'pc_spinal_measured','wrong')


class HardwareClock(Bridge):
    mode='hardware'


if __name__=='__main__':
    unittest.main()
