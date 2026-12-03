#ifndef WNOJ_EST_GRAVITY_HPP
#define WNOJ_EST_GRAVITY_HPP

// Gravity estimator on S2 manifold.
//
// Represents gravity as a 3D vector constrained to ||g|| = G_m_s2.
// The error state lives in the 2D tangent space of S2.
//
// Process model: ḡ = 0  (gravity is constant)
//   → F_aug = I₂, Q_aug = 0₂ (no process noise)
//
// IMU measurement contribution:
//   f_b = Rᵀ * (a - g)
//   ∂f_b/∂δg = Rᵀ * skew(g) * B   (3×2, only in acc rows)
//
// LiDAR measurement: no dependency on gravity → H_lidar = 0
//
// Pattern: this struct satisfies the augmentation interface documented in
// wnoj_aug_state.hpp. Future augmentations (extrinsics, bias) should follow
// the same pattern.

#include <Eigen/Dense>
#include "common_lib.h"
#include "so3_math.h"
#include "s2_math.hpp"
#include "wnoj_state.hpp"

struct GravityEstimator {
    static constexpr int AUG_DIM = 2;

    V3D gravity;                      // current estimate (||g|| = G_m_s2)
    Eigen::Matrix<double, 3, 2> B;   // cached tangent basis at current gravity
    double init_cov_scale;            // configurable initial uncertainty

    GravityEstimator()
        : gravity(0, 0, -G_m_s2)
        , init_cov_scale(4.0)
    {
        B = s2::compute_basis(gravity);
    }

    // Initialize gravity direction from mean accelerometer reading.
    // Assumes vehicle is roughly stationary: mean_acc ≈ -g.
    void init_from_imu(const V3D &mean_acc) {
        V3D g_dir = -mean_acc.normalized();
        gravity = g_dir * G_m_s2;
        B = s2::compute_basis(gravity);
    }

    // Process model Jacobian: F_aug (2×2).
    // Gravity is constant → F = I₂.
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> F_aug() const {
        return Eigen::Matrix<double, AUG_DIM, AUG_DIM>::Identity();
    }

    // Process noise covariance: Q_aug (2×2).
    // Gravity is constant → no process noise.
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> Q_aug() const {
        return Eigen::Matrix<double, AUG_DIM, AUG_DIM>::Zero();
    }

    // Augmented part of IMU measurement Jacobian: H_grav (6×2).
    // Only the acceleration rows are non-zero.
    //
    // f_b = Rᵀ * (a - g)
    // ∂f_b/∂g = -Rᵀ
    // ∂g/∂δg = -skew(g) * B  (S2 Jacobian at δ=0)
    // Therefore: ∂f_b/∂δg = -Rᵀ * (-skew(g) * B) = Rᵀ * skew(g) * B
    Eigen::Matrix<double, 6, AUG_DIM> H_imu(const WNOJState &s) const {
        Eigen::Matrix<double, 6, AUG_DIM> H;
        H.setZero();
        H.topRows<3>() = s.R.transpose() * skew_sym_mat(gravity) * B;
        // Gyro rows: zero (gravity does not affect angular velocity)
        return H;
    }

    // Augmented part of LiDAR measurement Jacobian: H_grav (M×2).
    // LiDAR point-to-plane does not depend on gravity → all zeros.
    Eigen::MatrixXd H_lidar(int M) const {
        return Eigen::MatrixXd::Zero(M, AUG_DIM);
    }

    // Apply correction in tangent space, then retract back to S2.
    void apply_correction(const Eigen::Matrix<double, AUG_DIM, 1> &delta) {
        gravity = s2::retract(gravity, delta);
        B = s2::compute_basis(gravity);  // recompute basis at new gravity
    }

    // Initial covariance for gravity tangent space (2×2).
    Eigen::Matrix<double, AUG_DIM, AUG_DIM> init_cov() const {
        return init_cov_scale * Eigen::Matrix<double, AUG_DIM, AUG_DIM>::Identity();
    }
};

#endif
