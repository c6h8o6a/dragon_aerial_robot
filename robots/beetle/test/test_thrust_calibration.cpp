#include <beetle/control/thrust_calibration.h>
#include <cassert>
#include <cmath>
#include <limits>
#include <iostream>

using namespace beetle_thrust_calibration;

double thrust(const SqrtReference& r, double pwm, double voltage)
{
  const double p = 100.0 * pwm;
  return (r.coefficient[0] + (r.coefficient[1]*p + r.coefficient[2]*p*p)/10.0)
      * std::pow(voltage/r.voltage, 2);
}

double pwm(const SqrtReference& r, double f, double voltage)
{
  const auto& c = r.coefficient;
  const double scaled = f * std::pow(r.voltage/voltage, 2);
  return (-c[1] + std::sqrt(c[1]*c[1]-40*c[2]*(c[0]-scaled)))/(200*c[2]);
}

int main()
{
  const SqrtReference baseline{22.2,18.44,{36.4201880726,-14.480281285,0.145649905}};
  for (double k : {1.0, 0.827, 1.025}) {
    const auto corrected = calibratedReference(baseline,k);
    const auto restart = calibratedReference(baseline,k);
    assert(corrected.coefficient == restart.coefficient);
    assert(corrected.voltage == baseline.voltage);
    assert(std::abs(corrected.max_thrust - k*baseline.max_thrust) < 1e-10);
    for(double v : {21.2,22.2,23.2})
      for(double p : {.72,.76,.80,.85}) {
        const double f = thrust(baseline,p,v);
        assert(std::abs(thrust(corrected,p,v)-k*f) < 1e-9);
        assert(std::abs(pwm(corrected,k*f,v)-p) < 1e-9);
      }
    for (double f : {2.,6.})
      assert(std::abs(pwm(corrected,scaleForce(f,k),22.2)-pwm(baseline,f,22.2)) < 1e-9);
  }
  for (double k : {0., -1., .74, 1.11, std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected=false;
    try { calibratedReference(baseline,k); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
  }
  auto bad=baseline;bad.coefficient[2]=0;
  bool rejected=false;
  try { calibratedReference(bad,1.); } catch(const std::runtime_error&) { rejected=true; }
  assert(rejected);
  std::cout << "Thrust calibration numerical tests passed\n";
}
