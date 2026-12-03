#ifndef WNOJ_EST_IMU_EXT_HPP
#define WNOJ_EST_IMU_EXT_HPP

// IMU-LiDAR extrinsic estimator.
//
//   R^L_I : IMU→LiDAR rotation (SO3), stored as rotation matrix.
//           Transpose (R^L_I)^T maps LiDAR→IMU for measurement prediction.
//   p^L_I : IMU position in LiDAR frame (Euclidean 3D).
//
// Measurement model (IMU):
//   f_pred = (R^L_I)^T * (R^T*(a-g) + α × p^L_I + ω × (ω × p^L_I))
//   ω_pred = (R^L_I)^T * ω
//
// Process model: constants. F_aug = I₆, Q_aug = 0₆.
//
// Satisfies the AugmentedState augmentation interface.

#include <Eigen/Dense>
#include "so3_math.h"
#include "wnoj_state.hpp"

struct ImuExtrinsicEstimator {
    static constexpr int AUG_DIM = 6;   // R(3 SO3) + p(3 Euclidean)

    M3D R_LI = Eye3d;                   // R^L_I: IMU → LiDAR
    V3D p_LI = Zero3d;                  // p^L_I: IMU in LiDAR frame

    // ---- Process model ----
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> F_aug() const {
        return Eigen::Matrix<double, AUG_DIM, AUG_DIM>::Identity();  // constants
    }
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> Q_aug() const {
        return Eigen::Matrix<double, AUG_DIM, AUG_DIM>::Zero();      // no noise
    }

    // ---- IMU Jacobian for R (6×3, SO3 tangent space) ----
    // δf = skew(f_pred)·δθ,  δω = skew(ω_pred)·δθ
    Eigen::Matrix<double, 6, 3> H_R(const V3D& f_pred,
                                     const V3D& omega_pred) const {
        Eigen::Matrix<double, 6, 3> H;
        V3D phi_LI = Log(R_LI);
        H.topRows<3>()    = skew_sym_mat(f_pred) * right_jacobian_SO3(phi_LI);
        H.bottomRows<3>() = skew_sym_mat(omega_pred) * right_jacobian_SO3(phi_LI);
        return H;
    }

    // ---- IMU Jacobian for p (6×3, Euclidean) ----
    // ∂f/∂p = (R^L_I)^T · [ skew(α) + ωωᵀ − |ω|²I ]   (α×p + centripetal term)
    // ∂ω/∂p = 0
    Eigen::Matrix<double, 6, 3> H_p(const WNOJState& s) const {
        Eigen::Matrix<double, 6, 3> H;
        H.setZero();
        H.topRows<3>() = R_LI.transpose()
                       * (skew_sym_mat(s.alpha)
                          + s.omega * s.omega.transpose()
                          - s.omega.dot(s.omega) * Matrix3d::Identity());
        return H;
    }

    // ---- Correction: SO3 retraction + p direct add ----
    // dx = [dr(3), dp(3)]
    void apply_correction(const Eigen::Matrix<double, AUG_DIM, 1>& dx) {
        V3D dr = dx.head<3>();
        V3D dp = dx.tail<3>();
        R_LI = R_LI * Exp(dr);   // right-multiply on SO3
        p_LI += dp;
    }

    // ---- Initial covariance ----
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> init_cov(
            double R_cov, double p_cov) const {
        Eigen::Matrix<double, AUG_DIM, AUG_DIM> cov;
        cov.setZero();
        cov.topLeftCorner<3,3>()     = R_cov * Matrix3d::Identity();
        cov.bottomRightCorner<3,3>() = p_cov * Matrix3d::Identity();
        return cov;
    }
};

#endif
