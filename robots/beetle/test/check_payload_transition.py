"""Compile the actual C++ transition methods against small ROS/hardware doubles."""
from pathlib import Path
import tempfile
import subprocess
root=Path(__file__).resolve().parents[1]
cpp=(root/'src/control/beetle_unified_controller.cpp').read_text()
h=(root/'include/beetle/control/beetle_unified_controller.h').read_text()
source=r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <cstdint>
#define ROS_INFO(...)
#define ROS_ERROR(...)
#define ROS_WARN(...)
double clock_s=100;
namespace ros {
struct Subscriber{};
struct Publisher{std::vector<double> data; template<class T> void publish(const T& msg){data=msg.data;}};
struct Time {static Time now(){return {};} double toSec(){return clock_s;}};
}
namespace std_msgs {
struct Float64MultiArray {std::vector<double> data;};
using Float64MultiArrayConstPtr=std::shared_ptr<const Float64MultiArray>;
}
namespace Eigen {
using Index=int;
struct VectorXd{int size(){return 16;} double operator()(int){return 1.;}};
struct Vector3d{
 double a,b,c;
 Vector3d(double x,double y,double z):a(x),b(y),c(z){}
 static Vector3d Zero(){return {0,0,0};}
 double x(){return a;} double y(){return b;} double z(){return c;}
};
}
struct ModuleModelDescriptor {double mass=1.5;bool is_passive=true;};
struct Command {std::vector<float> full_thrusts={10,10,10,10};};
struct BeetleUnifiedController {
 BeetleUnifiedController* navigator_=this;
 std::vector<int> getAssemblyIds(){return {1,2,3};}
 int id=1; int getMyID(){return id;} int getLeaderID(){return 1;}
 double getAllocationThrustLimit(){return 30;}
 bool getModuleModelDescriptor(int,ModuleModelDescriptor& out){out.mass=1.5+online_payload_mass_;return true;}
 bool copySpinalComponents(std::vector<int>,Eigen::VectorXd&){return true;}
 std::map<int,Command> getModuleCommands(){return {{1,{}},{3,{}}};}
 std::mutex module_model_mutex_;
 bool spinal_observer_input_=true, use_external_formation_model_=false;
 double formation_mass_=8;
 int motor_num_per_module_=4;
 uint64_t module_model_revision_=0;
 bool advanceOnlinePayloadModel(bool,bool);
 void rollbackOnlinePayloadStep();
"""
source+=h[h.index('  double online_payload_mass_'):h.index('  mutable std::mutex allocation_mutex_',h.index('  double online_payload_mass_'))]
source+='};\n'+cpp[cpp.index('void BeetleUnifiedController::onlinePayloadCallback'):cpp.index('bool BeetleUnifiedController::updateFormationGeometry()')]
core=source
source+=r"""
int main(){
 for(int scenario=0;scenario<7;++scenario){
  BeetleUnifiedController c;
  c.online_payload_enabled_=true;
  auto tick=[&](double t,int phase,bool ready=true){
   clock_s=t;
   auto m=std::make_shared<std_msgs::Float64MultiArray>();
   m->data={double(phase),12.,103.,.5,.04,-.02,0.,4.,20.,t};
   if(scenario==4 && phase==2)m->data[4]=.09;
   if(scenario==5 && phase==4)m->data[9]=t-1.;
   if(phase)c.onlinePayloadCallback(m);
   return c.advanceOnlinePayloadModel(ready,true);
  };
  tick(100.,1);
  tick(100.3,2);
  for(int i=0;i<=46;++i){
   double t=102.5+i*.1;
   int phase=(scenario==1 || (scenario==2 && t>104.))?0:4;
   if(scenario==3 && i==10)phase=3;
   bool changed=tick(t,phase,scenario!=6 || i!=10);
   if(scenario==0 && changed && c.online_payload_step_==20){
     assert(c.online_payload_mass_==.5 && c.online_payload_finished_);
     c.rollbackOnlinePayloadStep();
     assert(c.online_payload_step_==19 && c.online_payload_finished_);
   }
  }
  assert(c.online_payload_finished_);
  if(scenario==0)assert(c.online_payload_step_==19);
  if(scenario==1 || scenario==4 || scenario==5)assert(c.online_payload_step_==0);
  if(scenario==2 || scenario==3 || scenario==6)assert(c.online_payload_step_>0 && c.online_payload_step_<10);
 }
}
"""
if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'check.cpp'
        path.write_text(source)
        exe=Path(d)/'check'
        subprocess.run(['g++','-std=c++14','-pthread',str(path),'-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
        print('7 transition scenarios passed')
