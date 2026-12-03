#ifndef WNOJ_AUG_STATE_HPP
#define WNOJ_AUG_STATE_HPP

// Sensor-driven augmented state manager for WNOJ-EKF.
//
// Architecture:
//   State = base 18D WNOJ + Σ(sensor augmentations)
//
//   Sensor → augmentation mapping:
//     LiDAR → none (observes p, φ only)
//     IMU   → S2 gravity (+2D on tangent space)
//     Future GNSS → position bias (+3D)
//
//   All EKF operations (predict, update, correct) run on the full
//   dimension uniformly.  Differences between sensors are captured
//   exclusively in which columns of the H matrix are non-zero.
//   No if-branches exist in the EKF math — only matrix sizes vary.
//
//   When aug_dim = 0 the system degenerates to standard 18D WNOJ EKF.
//
// Adding a new sensor augmentation:
//   1. Create wnoj_est_xxx.hpp with the estimator struct
//   2. Add it as a member and enable flag
//   3. total_dim() includes its AUG_DIM
//   4. Its H block is appended in the sensor's update method
//   5. apply_correction() dispatches to its retraction

#include <Eigen/Dense>
#include <fstream>
#include "wnoj_state.hpp"
#include "wnoj_meas_imu.hpp"
#include "wnoj_meas_lidar.hpp"
#include "wnoj_est_gravity.hpp"
#include "wnoj_est_imu_ext.hpp"
#include "wnoj_est_imu_bias.hpp"

using namespace std;

struct AugmentedState {
    WNOJState& base;              // reference to global g_state

    // ---- Sensor augmentations ----
    bool imu_enabled = false;
    GravityEstimator grav;        // IMU → S2 gravity (2D)

    bool ext_enabled = false;
    ImuExtrinsicEstimator ext;    // IMU → extrinsic R^L_I, p^L_I (6D)

    // Fixed (non-estimated) extrinsic compensation: the lever-arm term
    // (α × p_LI, see IMUMeasurement::compute_with_extrinsic) enters the IMU
    // residual and Jacobians, but R_LI/p_LI stay OUT of the state.
    // Ablation mode A4: isolates lever-arm *modelling* from online extrinsic
    // *estimation* (reviewer R1.3). Active only when ext_est is disabled.
    bool ext_fixed_en = false;
    M3D ext_R_fixed = Eye3d;
    V3D ext_p_fixed = Zero3d;

    bool bias_enabled = false;
    ImuBiasEstimator bias;        // IMU → accel bias ba, gyro bias bg (6D)
    double Q_ba = 1e-4;           // accel bias process noise (m/s²)²/s
    double Q_bg = 1e-6;           // gyro bias process noise (rad/s)²/s

    // ---- Full covariance ----
    MatrixXd P_full;              // (total_dim × total_dim)

    // Time-handling diagnostics (v1.1): counters for out-of-order predict
    // targets. Both stay 0 under the chronological event loop unless the
    // source data itself is non-monotonic or gappy.
    long cnt_backward_dt = 0;     // predict target earlier than last_time
    long cnt_dt_gap      = 0;     // predict gap > 1 s (state not propagated)

    explicit AugmentedState(WNOJState& base_ref) : base(base_ref) {}

    // ---- Dimension ----
    int aug_dim() const { return (imu_enabled?2:0) + (ext_enabled?6:0) + (bias_enabled?6:0); }
    int total_dim() const { return WNOJ_DIM + aug_dim(); }

    // Offsets in augmented state vector:
    //   [base(18), grav(2), bias(6), ext_R(3), ext_p(3)]
    int off_grav() const { return WNOJ_DIM; }
    int off_bias() const { return WNOJ_DIM + (imu_enabled?2:0); }
    int off_ext()  const { return off_bias() + (bias_enabled?6:0); }

    // ---- Initialisation ----
    void init(bool enable_imu, double grav_cov_scale, const V3D& mean_acc,
              IMUMeasurement& imu_meas,
              bool enable_ext, double ext_R_cov, double ext_p_cov,
              const M3D& R_LI_init, const V3D& p_LI_init,
              bool enable_bias, double Q_ba, double Q_bg,
              double bias_ba_cov, double bias_bg_cov);

    // ---- Unified predict (zero branches in EKF math) ----
    //   Φ_aug = block_diag(Φ_base, F_aug)    F_aug = I₂ or empty
    //   Ψ_aug = [Ψ_base; 0]                   gravity has no process noise
    //   P_full = Φ_aug·P_full·Φ_augᵀ + Ψ_aug·Q·Ψ_augᵀ
    void predict(double target_time);

    // ---- Unified IMU update (zero branches in EKF math) ----
    //   H_full = [H_base(6×18), H_grav(6×aug_dim)]
    //   Standard KF: K = P·Hᵀ·(H·P·Hᵀ+R)⁻¹, Joseph covariance
    void imu_update(IMUMeasurement& imu_meas,
                    const V3D& z_acc, const V3D& z_gyro);

    // ---- Unified LiDAR update (zero branches in EKF math) ----
    //   H_full = [H_base(M×18), zeros(M×aug_dim)]
    //   Information form: K = (R⁻¹HᵀH + P⁻¹)⁻¹R⁻¹Hᵀ
    int lidar_update(LiDARPlaneMeasurement& lidar_meas,
                     PointCloudXYZI& cloud,
                     KD_TREE<PointType>& ikdtree,
                     int max_iter, double R_noise,
                     vector<PointVector>& nearest_points);

    // ---- Apply correction (dispatches to active augmentations) ----
    void apply_correction(const VectorXd& dx);

    // ---- Logging (adapts to total_dim) ----
    void write_log_header(ofstream& slog) const;
    void write_log_state(ofstream& slog, double timestamp) const;
};


// ====== Implementation ===============================================

inline void AugmentedState::init(bool enable_imu, double grav_cov_scale,
                                  const V3D& mean_acc,
                                  IMUMeasurement& imu_meas,
                                  bool enable_ext, double ext_R_cov, double ext_p_cov,
                                  const M3D& R_LI_init, const V3D& p_LI_init,
                                  bool enable_bias, double q_ba, double q_bg,
                                  double bias_ba_cov, double bias_bg_cov) {
    imu_enabled = enable_imu;
    ext_enabled = enable_ext && enable_imu;
    bias_enabled = enable_bias && enable_imu;
    Q_ba = q_ba; Q_bg = q_bg;

    int n = total_dim();
    P_full.setZero(n, n);
    P_full.topLeftCorner(WNOJ_DIM, WNOJ_DIM) = base.P;

    if (imu_enabled) {
        grav.init_cov_scale = grav_cov_scale;
        grav.init_from_imu(mean_acc);
        P_full.block<2,2>(off_grav(), off_grav()) = grav.init_cov();
        imu_meas.gravity = grav.gravity;
        printf("Gravity S2 init: (%.4f, %.4f, %.4f)  ||g||=%.4f\n",
               grav.gravity(0), grav.gravity(1), grav.gravity(2),
               grav.gravity.norm());
    }

    if (bias_enabled) {
        int o = off_bias();
        P_full.block<6,6>(o, o) = bias.init_cov(bias_ba_cov, bias_bg_cov);
        printf("IMU bias init: ba=(0,0,0), bg=(0,0,0)\n");
    }

    if (ext_enabled) {
        ext.R_LI = R_LI_init;
        ext.p_LI = p_LI_init;
        int o = off_ext();
        P_full.block<6,6>(o, o) = ext.init_cov(ext_R_cov, ext_p_cov);
        printf("Extrinsic init: R_LI=I, p_LI=(%.4f,%.4f,%.4f)\n",
               ext.p_LI(0), ext.p_LI(1), ext.p_LI(2));
    }
}


inline void AugmentedState::predict(double target_time) {
    double dt = target_time - base.last_time;
    if (dt <= 0) {
        // Clock regression: NEVER move the clock (and hence the state
        // validity point) backwards. v1.0 silently rewound last_time while
        // keeping the state — under the chronological event loop this can
        // only trigger on non-monotonic source data; count it.
        if (dt < -1e-9) cnt_backward_dt++;
        return;
    }
    if (dt > 1.0) {
        // Data gap > 1 s: keep v1.0 behaviour (skip propagation, realign
        // clock) but surface it in diagnostics.
        cnt_dt_gap++;
        base.last_time = target_time;
        return;
    }

    // State propagation (no covariance)
    base.propagate_state(target_time);

    // Base Jacobians
    auto Phi_base = base.compute_Phi(dt);
    auto Psi_base = base.compute_Psi(dt);

    // Build augmented Φ = block_diag(Φ_base, F_aug)
    // When aug_dim=0: Φ_aug = Φ_base (18×18 Identity overwritten)
    // When aug_dim=2: Φ_aug = block_diag(Φ_base, I₂)
    int n = total_dim();
    MatrixXd Phi_aug = MatrixXd::Identity(n, n);
    Phi_aug.topLeftCorner(WNOJ_DIM, WNOJ_DIM) = Phi_base;

    // Build augmented Ψ = [Ψ_base; zeros(aug, 6)]
    // When aug_dim=0: Ψ_aug = Ψ_base (18×6)
    // When aug_dim=2: Ψ_aug = [Ψ_base; 0₂×₆]
    MatrixXd Psi_aug = MatrixXd::Zero(n, WNOJ_NOISE_DIM);
    Psi_aug.topRows(WNOJ_DIM) = Psi_base;

    // Covariance propagation
    double paa_pre = P_full(6, 6);
    P_full = Phi_aug * P_full * Phi_aug.transpose()
           + Psi_aug * base.Q * Psi_aug.transpose();

    // Debug: covariance propagation accounting (WNOJ_DEBUG=1)
    if (getenv("WNOJ_DEBUG") && P_full(6, 6) > 4.0 * max(paa_pre, 1e-9) + 0.02)
        fprintf(stderr, "PRED JUMP dt=%.4f Paa %.3e -> %.3e\n",
                dt, paa_pre, P_full(6, 6));

    // Add IMU bias process noise (random walk)
    if (bias_enabled) {
        double q_ba_dt = Q_ba * dt;
        double q_bg_dt = Q_bg * dt;
        bias.add_process_noise(P_full, off_bias(), q_ba_dt, q_bg_dt);
    }

    P_full = 0.5 * (P_full + P_full.transpose());

    // Sync base.P
    base.P = P_full.topLeftCorner(WNOJ_DIM, WNOJ_DIM);
}


inline void AugmentedState::imu_update(IMUMeasurement& imu_meas,
                                        const V3D& z_acc, const V3D& z_gyro) {
    int n = total_dim();
    V3D g_curr = imu_enabled ? grav.gravity : imu_meas.gravity;

    Matrix<double, 6, 1> res;
    Matrix<double, 6, WNOJ_DIM> H_base;

    V3D f_pred, omega_pred;

    V3D ba = bias_enabled ? bias.ba : Zero3d;
    V3D bg = bias_enabled ? bias.bg : Zero3d;

    if (ext_enabled) {
        imu_meas.compute_with_extrinsic(base, ext.R_LI, ext.p_LI, g_curr,
                                         ba, bg, z_acc, z_gyro, res, H_base,
                                         f_pred, omega_pred);
    } else if (ext_fixed_en) {
        // Fixed-extrinsic mode (ablation A4): lever arm compensated with a
        // constant calibration, extrinsic not part of the error state.
        imu_meas.compute_with_extrinsic(base, ext_R_fixed, ext_p_fixed, g_curr,
                                         ba, bg, z_acc, z_gyro, res, H_base,
                                         f_pred, omega_pred);
    } else {
        imu_meas.compute(base, g_curr, ba, bg, z_acc, z_gyro, res, H_base);
        f_pred = H_base.block<3,3>(0,6) * base.a
               + H_base.block<3,3>(0,9) * base.phi;
        omega_pred = base.omega;
    }

    // Build H_full = [H_base | H_grav | H_R | H_p] — only active blocks
    MatrixXd H_full(6, n);
    H_full.leftCols(WNOJ_DIM) = H_base;

    if (imu_enabled) {
        if (ext_enabled || ext_fixed_en) {
            // Gravity Jacobian under an extrinsic rotation R_LI (estimated or
            // fixed): ∂f/∂δg = R_LIᵀ · Rᵀ · skew(g) · B
            const M3D &R_ext = ext_enabled ? ext.R_LI : ext_R_fixed;
            Matrix<double, 3, 2> Hg_acc = R_ext.transpose()
                * base.R.transpose()
                * skew_sym_mat(grav.gravity)
                * grav.B;
            Matrix<double, 6, 2> Hg;
            Hg.setZero();
            Hg.topRows<3>() = Hg_acc;
            H_full.block(0, off_grav(), 6, 2) = Hg;
        } else {
            H_full.block(0, off_grav(), 6, 2) = grav.H_imu(base);
        }
    }

    if (bias_enabled) {
        int o = off_bias();
        H_full.block(0, o,     6, 3) = bias.H_ba();
        H_full.block(0, o + 3, 6, 3) = bias.H_bg();
    }

    if (ext_enabled) {
        H_full.block(0, off_ext(),     6, 3) = ext.H_R(f_pred, omega_pred);
        H_full.block(0, off_ext() + 3, 6, 3) = ext.H_p(base);
    }

    // Standard KF update
    Matrix<double, 6, 6> S = H_full * P_full * H_full.transpose() + imu_meas.R_noise;
    MatrixXd K = P_full * H_full.transpose() * S.inverse();
    VectorXd dx = K * res;

    // Joseph covariance
    MatrixXd IKH = MatrixXd::Identity(n, n) - K * H_full;
    P_full = IKH * P_full * IKH.transpose() + K * imu_meas.R_noise * K.transpose();
    P_full = 0.5 * (P_full + P_full.transpose());

    apply_correction(dx);

    // Sync base.P and measurement model gravity
    base.P = P_full.topLeftCorner(WNOJ_DIM, WNOJ_DIM);
    if (imu_enabled) imu_meas.gravity = grav.gravity;
}


inline int AugmentedState::lidar_update(LiDARPlaneMeasurement& lidar_meas,
                                         PointCloudXYZI& cloud,
                                         KD_TREE<PointType>& ikdtree,
                                         int max_iter, double R_noise,
                                         vector<PointVector>& nearest_points) {
    int n = total_dim();

    // Save propagated covariance for iterative re-linearisation
    MatrixXd P_prop = P_full;

    VectorXd lidar_res;
    MatrixXd lidar_H;
    vector<bool> pt_sel;
    int M = 0;

    // Convergence gate: only re-do ikd-tree search when state correction
    // is still significant (matches FAST-LIO's ekfom_data.converge pattern).
    bool need_research = true;
    double prev_dx_norm = INFINITY;

    for (int iter = 0; iter < max_iter; iter++) {
        P_full = P_prop;  // reset to propagated

        M = lidar_meas.compute(base, cloud, ikdtree, true,
                               lidar_res, lidar_H, pt_sel, nearest_points,
                               need_research);
        if (M == 0) continue;

        // Build H_full = [H_base(M×18), zeros(M×aug)]
        // rightCols(0).setZero() is a valid no-op for aug_dim=0
        MatrixXd H_full(M, n);
        H_full.leftCols(WNOJ_DIM) = lidar_H;
        H_full.rightCols(n - WNOJ_DIM).setZero();

        // Information form: K = (R⁻¹HᵀH + P⁻¹)⁻¹ R⁻¹ Hᵀ
        double r_inv = 1.0 / R_noise;
        MatrixXd P_inv = P_full.inverse();
        MatrixXd K = (r_inv * H_full.transpose() * H_full + P_inv).inverse()
                   * r_inv * H_full.transpose();

        VectorXd dx = K * lidar_res;

        // Debug: innovation + correction breakdown (WNOJ_DEBUG=1)
        if (getenv("WNOJ_DEBUG")) {
            double res_rms = lidar_res.norm() / sqrt((double)M);
            double res_max = lidar_res.cwiseAbs().maxCoeff();
            fprintf(stderr, "LU it=%d M=%d res_rms=%.5f res_max=%.5f "
                    "dx[p]=%.4f dx[v]=%.4f dx[a]=%.4f dx[phi]=%.5f dx[w]=%.5f "
                    "Paa=%.3e Pxz[a]=[%.2e %.2e %.2e | %.2e %.2e %.2e]\n",
                    iter, M, res_rms, res_max,
                    dx.segment<3>(0).norm(), dx.segment<3>(3).norm(),
                    dx.segment<3>(6).norm(), dx.segment<3>(9).norm(),
                    dx.segment<3>(12).norm(), P_full(6, 6),
                    P_full(6, 0), P_full(6, 3), P_full(6, 9),
                    P_full(7, 4), P_full(7, 10), P_full(8, 11));
        }

        MatrixXd IKH = MatrixXd::Identity(n, n) - K * H_full;
        P_full = IKH * P_full;
        P_full = 0.5 * (P_full + P_full.transpose());

        apply_correction(dx);

        // Convergence check: stop re-searching when dx shrinks below threshold.
        // dx includes position(m), velocity(m/s), rotation(rad) — a norm
        // below 5e-3 means sub-mm-level corrections, indicating convergence.
        // Matches FAST-LIO's ekfom_data.converge with epsi ≈ 0.001.
        double dx_norm = dx.head<WNOJ_DIM>().norm();
        // if (dx_norm < 5e-3)
        //     need_research = false;
        // else
        //     need_research = true;
        need_research = false;
        prev_dx_norm = dx_norm;
    }

    base.P = P_full.topLeftCorner(WNOJ_DIM, WNOJ_DIM);
    return M;
}


inline void AugmentedState::apply_correction(const VectorXd& dx) {
    base.apply_correction(dx.head<WNOJ_DIM>());
    if (imu_enabled)
        grav.apply_correction(dx.segment<2>(off_grav()));
    if (bias_enabled)
        bias.apply_correction(dx.segment<6>(off_bias()));
    if (ext_enabled)
        ext.apply_correction(dx.segment<6>(off_ext()));
}


inline void AugmentedState::write_log_header(ofstream& slog) const {
    slog << "timestamp,p_x,p_y,p_z,v_x,v_y,v_z,a_x,a_y,a_z,"
         << "roll,pitch,yaw,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z";
    if (imu_enabled)
        slog << ",grav_x,grav_y,grav_z";
    if (bias_enabled)
        slog << ",ba_x,ba_y,ba_z,bg_x,bg_y,bg_z";
    if (ext_enabled)
        slog << ",ext_r_roll,ext_r_pitch,ext_r_yaw"
             << ",ext_p_x,ext_p_y,ext_p_z";
    for (int k = 0; k < total_dim(); k++)
        slog << ",P" << k << k;
    slog << endl;
}


inline void AugmentedState::write_log_state(ofstream& slog, double timestamp) const {
    V3D euler = RotMtoEuler(base.R);
    slog << timestamp
         << "," << base.p(0) << "," << base.p(1) << "," << base.p(2)
         << "," << base.v(0) << "," << base.v(1) << "," << base.v(2)
         << "," << base.a(0) << "," << base.a(1) << "," << base.a(2)
         << "," << euler(0) << "," << euler(1) << "," << euler(2)
         << "," << base.omega(0) << "," << base.omega(1) << "," << base.omega(2)
         << "," << base.alpha(0) << "," << base.alpha(1) << "," << base.alpha(2);
    if (imu_enabled)
        slog << "," << grav.gravity(0) << "," << grav.gravity(1) << "," << grav.gravity(2);
    if (bias_enabled)
        slog << "," << bias.ba(0) << "," << bias.ba(1) << "," << bias.ba(2)
             << "," << bias.bg(0) << "," << bias.bg(1) << "," << bias.bg(2);
    if (ext_enabled) {
        V3D ext_euler = RotMtoEuler(ext.R_LI);
        slog << "," << ext_euler(0) << "," << ext_euler(1) << "," << ext_euler(2)
             << "," << ext.p_LI(0) << "," << ext.p_LI(1) << "," << ext.p_LI(2);
    }
    for (int k = 0; k < total_dim(); k++)
        slog << "," << P_full(k, k);
    slog << endl;
}

#endif
