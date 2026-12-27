"""Non-ROS protocol simulation. No transports, motors, flight dynamics or real observer."""
from pathlib import Path
import argparse
import subprocess
import tempfile
from check_payload_transition import core
from test_pc_spinal_payload import Bridge, Obj

driver = core + r"""
#include <iostream>
#include <iomanip>
int main(){
  BeetleUnifiedController pair[2];
  pair[1].id=3;
  for(auto& c:pair)c.online_payload_enabled_=true;
  int valid,send;
  std::cout<<std::setprecision(17);
  while(std::cin>>clock_s>>valid>>send){
    auto m=std::make_shared<std_msgs::Float64MultiArray>();
    if(send){m->data.resize(10);for(double& v:m->data)std::cin>>v;}
    for(auto& c:pair){
      if(send)c.onlinePayloadCallback(m);
      c.advanceOnlinePayloadModel(valid,true);
      // Stand-in for successful geometry recomputation only.
      c.formation_mass_=8.+c.online_payload_mass_;
      for(double v:c.online_payload_status_pub_.data)std::cout<<v<<" ";
      std::cout<<c.online_payload_step_<<" ";
    }
    std::cout<<std::endl;
  }
}
"""


def run(exe, fault, mass, x, y):
    ctx = Bridge()
    ctx.setUp()
    try:
        n = ctx.n
        outgoing = []
        n.online_pub.publish.side_effect = lambda msg: outgoing.append(msg.data)
        # Synthetic equilibrium: assembly and box origins coincide, yaw = pi.
        # Known offsets 0.4 kg, 0.1 and 0.2 Nm. Gravity = 10 in this fixture.
        n.bias_xy=(0.,0.)
        n.gain_xy=(1.,1.)
        ctx.w.force.z = -(mass+.4)*10
        ctx.w.torque.x = .1 + y*mass*10
        ctx.w.torque.y = .2 - x*mass*10
        steps = [0,0]
        with subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
            try:
                for j in range(600):
                    ctx.now = 100+j/10.
                    ctx.telemetry()
                    if fault == 'pwm' and j>=555:
                        n.observer_modules[1].on_pulses(Obj(motor_value=[1700]*4))
                    valid = all(m.healthy() for m in n.observer_modules)
                    ctx.safety_poses(include_box=not (fault == 'box' and j>=555),
                                     missing_robot=3 if fault == 'ground_truth' and j>=555 else None)
                    for tick in range(4):
                        req = outgoing.pop(0) if outgoing else []
                        data = [ctx.now+tick*.025,int(valid),int(bool(req))]+req
                        print(*data,file=proc.stdin,flush=True)
                        values = list(map(float,proc.stdout.readline().split()))
                        assert len(values)==18
                        for k,mid in enumerate((1,3)):
                            v = values[9*k:9*k+9]
                            if tick==0:
                                n.on_online_status(Obj(data=v[:8]),mid)
                            steps[k] = int(v[-1])
                    if not any(steps):
                        ctx.sample()
                    if j==510:
                        assert n.approve_payload(ctx.cmd).success
                        assert abs(n.online_request[4]-x)<1e-8 and abs(n.online_request[5]-y)<1e-8
                    n.on_online_timer(None)
                assert steps[0]==steps[1]
                if fault:
                    assert 0<steps[0]<20 and not n.online_applied_seen and n.online_phase==3
                else:
                    assert steps==[20,20] and n.online_applied_seen and abs(n.saved_applied[-1]-8.-mass)<1e-8
                print(fault + ' fault' if fault else 'normal','steps',steps,'applied',n.online_applied_seen,
                      'candidate kg,x,y:',n.online_request[3:6])
            finally:
                proc.stdin.close()
    finally:
        ctx.doCleanups()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mass',type=float,default=.5,help='kg')
    parser.add_argument('--x',type=float,default=.045,help='box x (m)')
    parser.add_argument('--y',type=float,default=0.,help='box y (m)')
    args=parser.parse_args()
    if not (.20<args.mass<.75 and abs(args.x)<.15 and abs(args.y)<.15):
        parser.error('test strictly inside the nominal estimator bounds')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'pair.cpp'
        path.write_text(driver)
        exe=Path(tmp)/'pair'
        subprocess.run(['g++','-std=c++14','-pthread',str(path),'-o',str(exe)],check=True)
        for fault in (None, 'pwm', 'box', 'ground_truth'):
            run(exe,fault,args.mass,args.x,args.y)
