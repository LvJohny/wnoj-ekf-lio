#ifndef WNOJ_EST_IMU_BIAS_HPP
#define WNOJ_EST_IMU_BIAS_HPP

// IMU bias estimator: accelerometer bias ba (3D) + gyroscope bias bg (3D).
//
// Both biases are expressed in the body (IMU) frame and modelled as
// random-walk processes:
//   ḃa = n_ba,  ḃg = n_bg
//
// Discrete-time:  b_{k+1} = b_k + w_k,  Q_d = Q_c * dt
// F_aug = I₆,  noise added directly to P_full bias blocks in predict.
//
// Measurement model (body-frame):
//   h_acc  = R^T·(a-g) + ba        (predicted specific force incl. bias)
//   h_gyro = ω + bg
// Residual res = z - h, correction applied additively (x += K·res), so the
// H blocks below are ∂h/∂b  →  +I₃  (NOT ∂res/∂b = -I₃).

#include <Eigen/Dense>
#include "wnoj_state.hpp"

struct ImuBiasEstimator {
    static constexpr int AUG_DIM = 6;

    V3D ba = Zero3d;    // accelerometer bias (m/s², body frame)
    V3D bg = Zero3d;    // gyroscope bias (rad/s, body frame)

    // Process model: constant + random walk noise
    Matrix<double, AUG_DIM, AUG_DIM> F_aug() const {
        return Matrix<double, AUG_DIM, AUG_DIM>::Identity();
    }

    // H_ba: 6×3  [+I₃; 0₃]   — H = ∂h/∂ba with h_acc = f_b_pred + ba
    Matrix<double, 6, 3> H_ba() const {
        Matrix<double, 6, 3> H;
        H.setZero();
        H.block<3,3>(0, 0) = Matrix3d::Identity();
        return H;
    }

    // H_bg: 6×3  [0₃; +I₃]   — H = ∂h/∂bg with h_gyro = omega + bg
    Matrix<double, 6, 3> H_bg() const {
        Matrix<double, 6, 3> H;
        H.setZero();
        H.block<3,3>(3, 0) = Matrix3d::Identity();
        return H;
    }

    // Correction: direct addition (Euclidean, no manifold)
    void apply_correction(const Matrix<double, AUG_DIM, 1>& dx) {
        ba += dx.head<3>();
        bg += dx.tail<3>();
    }

    // Initial covariance
    Matrix<double, AUG_DIM, AUG_DIM> init_cov(double cov_ba, double cov_bg) const {
        Matrix<double, AUG_DIM, AUG_DIM> P;
        P.setZero();
        P.block<3,3>(0, 0) = cov_ba * Matrix3d::Identity();
        P.block<3,3>(3, 3) = cov_bg * Matrix3d::Identity();
        return P;
    }

    // Add process noise to P_full bias blocks:
    //   P_ba += q_ba * dt,  P_bg += q_bg * dt
    void add_process_noise(MatrixXd& P_full, int offset,
                           double q_ba_dt, double q_bg_dt) const {
        for (int i = 0; i < 3; i++) {
            P_full(offset + i,     offset + i)     += q_ba_dt;
            P_full(offset + 3 + i, offset + 3 + i) += q_bg_dt;
        }
    }
};

#endif
