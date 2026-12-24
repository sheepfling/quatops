# Changelog

## 0.1.0a0 (unreleased)

Initial attitude and gyro bias MEKF with vector and attitude observations,
Solà, closed-form, Van Loan and compiled covariance propagation.

- Added optional `max_nis` rejection for vector and attitude measurements.
  Rejected observations return the prior state by identity.
