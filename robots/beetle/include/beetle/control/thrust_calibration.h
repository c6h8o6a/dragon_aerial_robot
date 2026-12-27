#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace beetle_thrust_calibration
{
// A deliberately bounded experimental calibration, in physical N.
// SQRT_MODE inverse: F = (c0 + (c1*p + c2*p^2)/10)*(V/Vref)^2.
// Multiplying every force-domain coefficient by k gives exactly F_new=k*F_old,
// without changing the PWM or voltage domain.
inline double scaleForce(double value, double k)
{
  if (!std::isfinite(k) || k < 0.75 || k > 1.10)
    throw std::runtime_error("thrust calibration scale must be finite and in [0.75, 1.10]");
  if (!std::isfinite(value) || !std::isfinite(value * k))
    throw std::runtime_error("non-finite thrust calibration value");
  return value * k;
}

struct SqrtReference
{
  double voltage;
  double max_thrust;
  std::array<double, 3> coefficient;
};

inline SqrtReference calibratedReference(const SqrtReference& nominal, double k)
{
  if (!std::isfinite(nominal.voltage) || nominal.voltage <= 0 ||
      nominal.max_thrust <= 0 || nominal.coefficient[2] <= 0)
    throw std::runtime_error("invalid nominal SQRT_MODE motor reference");
  SqrtReference corrected = nominal;
  corrected.max_thrust = scaleForce(nominal.max_thrust, k);
  for (auto& c : corrected.coefficient) c = scaleForce(c, k);
  return corrected;
}
}  // namespace beetle_thrust_calibration
