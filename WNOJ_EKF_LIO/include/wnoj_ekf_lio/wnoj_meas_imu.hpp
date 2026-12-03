#ifndef WNOJ_MEAS_IMU_HPP
#define WNOJ_MEAS_IMU_HPP

#include <Eigen/Dense>
#include "wnoj_state.hpp"

using namespace Eigen;

// IMU measurement: 6D = [specific_force(3), angular_velocity(3)]
// Measurement equation:
//   f_b_pred   = R^T * (a - gravity)    (specific force in body frame)
//   omega_b_pred = omega                 (angular velocity in body frame)
// Residual: z_meas - h_pred

struct IMUMeasurement {
    V3D gravity  = V3D(0, 0, -G_m_s2);
    int meas_dim = 6;

    // Measurement noise covariance (6x6)
    Matrix<double, 6, 6> R_noise;

    IMUMeasurement() {
        R_noise.setZero();
        R_noise.diagonal() << 1.0, 1.0, 1.0, 0.01, 0.01, 0.01;  // default: acc=1, gyro=0.01
    }

    void set_noise(double acc_xy_var, double acc_z_var,
                    double gyro_xy_var, double gyro_z_var) {
        R_noise.setZero();
        R_noise.diagonal() << acc_xy_var, acc_xy_var, acc_z_var,
                              gyro_xy_var, gyro_xy_var, gyro_z_var;
    }

    // z = [acc_body_x, acc_body_y, acc_body_z, gyro_body_x, gyro_body_y, gyro_body_z]
    // Version with explicit gravity override + bias (for gravity/bias estimation)
    void compute(const WNOJState &s,
                 const V3D &gravity_override,
                 const V3D &ba, const V3D &bg,
                 const V3D &z_acc, const V3D &z_gyro,
                 Matrix<double, 6, 1> &residual,
                 Matrix<double, 6, WNOJ_DIM> &H) const
    {
        V3D a_minus_g = s.a - gravity_override;
        V3D f_b_pred = s.R.transpose() * a_minus_g;
        V3D omega_b_pred = s.omega;

        residual.segment<3>(0) = z_acc  - f_b_pred - ba;
        residual.segment<3>(3) = z_gyro - omega_b_pred - bg;

        H.setZero();
        H.block<3,3>(0, 6) = s.R.transpose();
        M3D Jr = right_jacobian_SO3(s.phi);
        H.block<3,3>(0, 9) = skew_sym_mat(f_b_pred) * Jr; // R^T·(a-g), used for φ Jacobian
        H.block<3,3>(3, 12) = Matrix3d::Identity(); // for omega
    }

    // Version with extrinsic parameters (R_LI, p_LI) and gravity override.
    // Full rigid-body lever-arm model (v1.1; HANDOVER1-R1 F11 — v1.0 omitted
    // the centripetal term): the accelerometer, mounted rigidly at p_LI in the
    // body frame, measures
    //   f_pred = (R_LI)^T · ( R^T·(a-g) + α × p_LI + ω × (ω × p_LI) )
    //   ω_pred = (R_LI)^T · ω
    void compute_with_extrinsic(const WNOJState &s,
                                const M3D &R_LI, const V3D &p_LI,
                                const V3D &gravity_override,
                                const V3D &ba, const V3D &bg,
                                const V3D &z_acc, const V3D &z_gyro,
                                Matrix<double, 6, 1> &residual,
                                Matrix<double, 6, WNOJ_DIM> &H,
                                V3D &f_pred, V3D &omega_pred) const
    {
        M3D R_LI_T = R_LI.transpose();
        V3D a_minus_g = s.a - gravity_override;
        V3D v_g = s.R.transpose() * a_minus_g;            // R^T·(a-g), pre-lever-arm
        V3D w_cross_wp = s.omega.cross(s.omega.cross(p_LI));   // centripetal
        f_pred   = R_LI_T * (v_g + s.alpha.cross(p_LI) + w_cross_wp);
        omega_pred = R_LI_T * s.omega;

        residual.segment<3>(0) = z_acc  - f_pred - ba;
        residual.segment<3>(3) = z_gyro - omega_pred - bg;

        H.setZero();
        M3D Jr = right_jacobian_SO3(s.phi);

        // ∂f/∂a = (R_LI)^T · R^T
        H.block<3,3>(0, 6) = R_LI_T * s.R.transpose();

        // ∂f/∂φ = (R_LI)^T · skew(v_g) · Jr   (v_g only, not full v_L)
        H.block<3,3>(0, 9) = R_LI_T * skew_sym_mat(v_g) * Jr;

        // ∂/∂ω [ω × (ω × p)] · u = u×(ω×p) + ω×(u×p)
        //                            = -skew(ω×p)·u - skew(ω)·skew(p)·u
        V3D w_cross_p = s.omega.cross(p_LI);
        H.block<3,3>(0, 12) = R_LI_T * (-skew_sym_mat(w_cross_p)
                                        - skew_sym_mat(s.omega) * skew_sym_mat(p_LI));

        // ∂f/∂α = -(R_LI)^T · skew(p_LI)
        H.block<3,3>(0, 15) = -R_LI_T * skew_sym_mat(p_LI);

        // ∂ω/∂ω = (R_LI)^T   (rigid body: same angular velocity everywhere)
        H.block<3,3>(3, 12) = R_LI_T;
    }

    // Original version using internal gravity member + bias
    void compute(const WNOJState &s,
                 const V3D &z_acc, const V3D &z_gyro,
                 Matrix<double, 6, 1> &residual,
                 Matrix<double, 6, WNOJ_DIM> &H) const
    {
        V3D a_minus_g = s.a - gravity;
        V3D f_b_pred = s.R.transpose() * a_minus_g;
        V3D v_g = f_b_pred;  // specific force without bias
        V3D omega_b_pred = s.omega;

        residual.segment<3>(0) = z_acc  - f_b_pred;
        residual.segment<3>(3) = z_gyro - omega_b_pred;

        H.setZero();
        H.block<3,3>(0, 6) = s.R.transpose();
        M3D Jr = right_jacobian_SO3(s.phi);
        H.block<3,3>(0, 9) = skew_sym_mat(v_g) * Jr;
        H.block<3,3>(3, 12) = Matrix3d::Identity();
    }
};

#endif
