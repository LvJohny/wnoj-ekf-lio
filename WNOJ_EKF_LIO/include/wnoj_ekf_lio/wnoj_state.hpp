#ifndef WNOJ_STATE_HPP
#define WNOJ_STATE_HPP

#include <Eigen/Dense>
#include "so3_math.h"

using namespace Eigen;

constexpr int WNOJ_DIM = 18;  // [p(3), v(3), a(3), phi(3), omega(3), alpha(3)]
constexpr int WNOJ_NOISE_DIM = 6;  // [n_jerk(3), n_ang_jerk(3)]

// Motion-prior selection for controlled ablations (reviewer R1.1).
// The deterministic kinematics (propagate_state / compute_Phi) are IDENTICAL
// for all three priors — the discrete transition of a constant-jerk model is
// also the exact transition of a constant-acceleration model (the noise-free
// parts coincide). Only the process-noise injection (compute_Psi) differs,
// i.e. which derivative is stochastically driven:
//   WNOJ      : white noise on jerk / angular jerk             (paper's prior)
//   WNOA      : white noise on acceleration / angular velocity (noise enters
//               a and omega; alpha receives no process noise)
//   CONST_ACC : no process noise (deterministic const-a / const-omega prior);
//               a tiny floor (q_floor_scale x the WNOJ Psi) keeps P positive
//               definite so the EKF update stays numerically well-posed.
// Q interpretation (see runner Q assembly):
//   WNOJ      : continuous PSD semantics (per rad/s^3 etc.)
//   WNOA      : per-step variance semantics (Psi(6:9,0:3)=I means
//               Var(a) += Q_a at every predict step; step sizes vary between
//               IMU ticks and LiDAR ticks — retune on data)
enum class PriorType { WNOJ, WNOA, CONST_ACC };

struct WNOJState {
    V3D p      = Zero3d;
    V3D v      = Zero3d;
    V3D a      = Zero3d;
    V3D phi    = Zero3d;  // rotation vector = log(R)
    M3D R      = Eye3d;
    V3D omega  = Zero3d;
    V3D alpha  = Zero3d;

    // Covariance matrix (18x18)
    Matrix<double, WNOJ_DIM, WNOJ_DIM> P;

    // Process noise: [sigma_jerk(3), sigma_ang_jerk(3)]
    Matrix<double, WNOJ_NOISE_DIM, WNOJ_NOISE_DIM> Q;

    // Motion-prior selection (default = paper's WNOJ). See PriorType above.
    PriorType prior_type = PriorType::WNOJ;
    double q_floor_scale = 1e-6;  // CONST_ACC: numerical floor scaling of Psi

    // Process-noise discretization semantics (v1.1, HANDOVER1-R1 F10):
    //   q_continuous = true (default): Q values are continuous-time spectral
    //     densities; the per-step injection is rescaled so the variance
    //     injected per unit time is step-size INDEPENDENT:
    //       WNOA: Q_step = q_acc  · dt      → Var(a) growth = q_acc · dt
    //       WNOJ: Q_step = q_jerk / dt      → Var(a) growth = q_jerk · dt (ZOH)
    //     calibrated to equal the legacy per-step value at dt = q_ref_dt.
    //     Under the chronological event loop the prediction step sizes are
    //     set by the sensor stream only, so effective process noise no longer
    //     depends on loop_rate / idle-tick cadence.
    //   q_continuous = false: v1.0 per-step semantics (fixed Q_cfg injected
    //     at every predict call) — kept for reproducing frozen racing runs.
    bool   q_continuous = true;
    double q_ref_dt     = 0.005;  // reference step (s) for legacy calibration

    // Last update timestamp (for auto dt computation in predict_to)
    double last_time = 0.0;

    // Helper: get 18D vector [p, v, a, phi, omega, alpha]
    Matrix<double, WNOJ_DIM, 1> to_vector() const {
        Matrix<double, WNOJ_DIM, 1> x;
        x << p, v, a, phi, omega, alpha;
        return x;
    }

    // Helper: set from vector
    void from_vector(const Matrix<double, WNOJ_DIM, 1> &x) {
        p     = x.segment<3>(0);
        v     = x.segment<3>(3);
        a     = x.segment<3>(6);
        phi   = x.segment<3>(9);
        omega = x.segment<3>(12);
        alpha = x.segment<3>(15);
        R = Exp(phi);
    }

    // --- Predict to target time (auto-computes dt = target - last_time) ---
    void predict_to(double target_time) {
        double dt = target_time - last_time;
        if (dt <= 0) return;                    // never rewind the clock
        if (dt > 1.0) { last_time = target_time; return; }
        last_time = target_time;

        // Translation: constant jerk model
        p = p + v * dt + 0.5 * a * dt * dt;
        v = v + a * dt;
        // a: random walk (white noise on jerk)

        // Rotation: right-multiply by body-frame angular increment
        V3D delta_phi = omega * dt + 0.5 * alpha * dt * dt;
        R = R * Exp(delta_phi);
        phi = Log(R);

        // Angular dynamics with omega-alpha coupling terms
        V3D omega_old = omega;
        omega = omega + alpha * dt
              - 0.5 * skew_sym_mat(omega_old) * alpha * dt * dt
              - 0.25 * skew_sym_mat(alpha) * omega_old * dt * dt;

        alpha = alpha - 0.5 * skew_sym_mat(omega_old) * alpha * dt;

        // Covariance propagation: P = Phi * P * Phi^T + Psi * Q * Psi^T
        auto Phi_mat = compute_Phi(dt);
        auto Psi_mat = compute_Psi(dt);
        P = Phi_mat * P * Phi_mat.transpose()
          + Psi_mat * Q * Psi_mat.transpose();
        // Enforce symmetry
        P = 0.5 * (P + P.transpose());
    }

    // --- EKF Update ---
    // dx = K * residual, then apply to state
    void apply_correction(const Matrix<double, WNOJ_DIM, 1> &dx) {
        p     += dx.segment<3>(0);
        v     += dx.segment<3>(3);
        a     += dx.segment<3>(6);
        phi   += dx.segment<3>(9);   // phi += dphi (direct addition in Lie algebra)
        R      = Exp(phi);
        omega += dx.segment<3>(12);
        alpha += dx.segment<3>(15);
    }

    // Propagate state only (no covariance update).
    // Used by AugmentedState which manages the full covariance separately.
    void propagate_state(double target_time) {
        double dt = target_time - last_time;
        if (dt <= 0) return;                    // never rewind the clock
        if (dt > 1.0) { last_time = target_time; return; }
        last_time = target_time;

        // Translation: constant jerk model
        p = p + v * dt + 0.5 * a * dt * dt;
        v = v + a * dt;

        // Rotation: right-multiply by body-frame angular increment
        V3D delta_phi = omega * dt + 0.5 * alpha * dt * dt;
        R = R * Exp(delta_phi);
        phi = Log(R);

        // Angular dynamics
        V3D omega_old = omega;
        omega = omega + alpha * dt
              - 0.5 * skew_sym_mat(omega_old) * alpha * dt * dt
              - 0.25 * skew_sym_mat(alpha) * omega_old * dt * dt;
        alpha = alpha - 0.5 * skew_sym_mat(omega_old) * alpha * dt;
    }

    void print(){
        V3D e = RotMtoEuler(R) * 180.0 / M_PI;
        printf("[IMU] p=(%.3f,%.3f,%.3f) v=(%.3f,%.3f,%.3f) a=(%.3f,%.3f,%.3f) att=(%.3f,%.3f,%.3f) w=(%.3f,%.3f,%.3f) aa=(%.3f,%.3f,%.3f)\n",
                p(0), p(1), p(2),
                v(0), v(1), v(2),
                a(0), a(1), a(2),
                e(0), e(1), e(2),
                omega(0), omega(1), omega(2),
                alpha(0), alpha(1), alpha(2));
    }

public:  // needed by AugmentedState for cross-covariance propagation
    // State transition Jacobian Phi (18x18)
    Matrix<double, WNOJ_DIM, WNOJ_DIM> compute_Phi(double dt) const {
        Matrix<double, WNOJ_DIM, WNOJ_DIM> F;
        F.setIdentity();

        // Translation blocks
        F.block<3,3>(0, 3) = Matrix3d::Identity() * dt;          // dp/dv
        F.block<3,3>(0, 6) = 0.5 * Matrix3d::Identity() * dt * dt; // dp/da
        F.block<3,3>(3, 6) = Matrix3d::Identity() * dt;          // dv/da

        // Rotation blocks: exact first-order chain rule for the nominal
        // update phi' = Log(Exp(phi)·Exp(delta)), delta = omega·dt + alpha·dt²/2
        // (this is precisely what propagate_state evaluates):
        //   dphi'/dphi   = Jr^{-1}(phi') · Exp(-delta) · Jr(phi)
        //   dphi'/delta  = Jr^{-1}(phi') · Jr(delta)
        // v1.0 approximated the phi/phi block with the identity and the
        // off-diagonal blocks with Jr^{-1}(phi) (the delta→0 limit), which
        // omits a first-order term (HANDOVER1-R1: deviation up to ~5.4e-3
        // on a 10 ms step). Verified against central differences.
        V3D delta = omega * dt + 0.5 * alpha * dt * dt;
        M3D R_rot = Exp(phi) * Exp(delta);          // = R_new before Log
        V3D phi_new = Log(R_rot);
        V3D delta_neg = -delta;
        M3D Jr_inv_new = right_jacobian_SO3_inv(phi_new);
        M3D Jr_delta = right_jacobian_SO3(delta);
        F.block<3,3>(9, 9)   = Jr_inv_new * Exp(delta_neg) * right_jacobian_SO3(phi);
        F.block<3,3>(9, 12)  = dt * Jr_inv_new * Jr_delta;               // dphi/domega
        F.block<3,3>(9, 15)  = 0.5 * dt * dt * Jr_inv_new * Jr_delta;    // dphi/dalpha

        // Angular velocity dynamics
        M3D skew_alpha = skew_sym_mat(alpha);
        M3D skew_omega = skew_sym_mat(omega);
        F.block<3,3>(12, 12) = Matrix3d::Identity() + 0.25 * dt * dt * skew_alpha;             // domega/domega
        F.block<3,3>(12, 15) = Matrix3d::Identity() * dt - 0.25 * dt * dt * skew_omega;       // domega/dalpha
        F.block<3,3>(15, 12) = 0.5 * dt * skew_alpha;                                          // dalpha/domega
        F.block<3,3>(15, 15) = Matrix3d::Identity() - 0.5 * dt * skew_omega;                   // dalpha/dalpha

        return F;
    }

    // Noise Jacobian Psi (18x6). Noise vector semantics per prior:
    //   WNOJ      w = [n_jerk(3), n_ang_jerk(3)]
    //   WNOA      w = [n_acc(3),  n_ang_vel(3)]
    //   CONST_ACC w as WNOJ, scaled by q_floor_scale (numerical floor only)
    // All variants follow the same discrete-injection ("jump and hold")
    // convention so the three priors stay structurally comparable.
    Matrix<double, WNOJ_DIM, WNOJ_NOISE_DIM> compute_Psi(double dt) const {
        Matrix<double, WNOJ_DIM, WNOJ_NOISE_DIM> G;
        G.setZero();

        M3D I3 = Matrix3d::Identity();
        M3D Jr_inv = right_jacobian_SO3_inv(phi);
        M3D skew_omega = skew_sym_mat(omega);
        M3D skew_alpha = skew_sym_mat(alpha);

        if (prior_type == PriorType::WNOA) {
            // n_acc -> position/velocity/acceleration
            G.block<3,3>(0, 0) = 0.5 * dt * dt * I3;  // dp/dn_acc
            G.block<3,3>(3, 0) = dt * I3;             // dv/dn_acc
            G.block<3,3>(6, 0) = I3;                  // da/dn_acc

            // n_ang_vel -> phi/omega (alpha receives no process noise in this
            // prior: its covariance only shrinks through measurements)
            G.block<3,3>(9, 3)  = dt * Jr_inv;        // dphi/dn_ang_vel
            G.block<3,3>(12, 3) = I3;                 // domega/dn_ang_vel

            // Continuous-density calibration: Var(a) growth = Q_step·1 →
            // Q_step = q_acc·dt (equals legacy Q_cfg at dt = q_ref_dt).
            if (q_continuous) G *= sqrt(dt / q_ref_dt);
            return G;
        }

        // WNOJ: n_jerk -> position/velocity/acceleration
        G.block<3,3>(0, 0) = 1.0 / 6.0 * dt * dt * dt * I3;  // dp/dn_jerk
        G.block<3,3>(3, 0) = 0.5 * dt * dt * I3;              // dv/dn_jerk
        G.block<3,3>(6, 0) = dt * I3;                          // da/dn_jerk

        // WNOJ: n_ang_jerk -> phi/omega/alpha
        G.block<3,3>(9, 3)  = 1.0 / 6.0 * dt * dt * dt * Jr_inv;  // dphi/dn_ang_jerk
        G.block<3,3>(12, 3) = 0.5 * dt * dt * I3
                            - 1.0/6.0 * dt * dt * dt * skew_omega
                            - 1.0/24.0 * dt * dt * dt * dt * skew_alpha;  // domega/dn_ang_jerk
        G.block<3,3>(15, 3) = dt * I3
                            - 0.5 * dt * dt * skew_omega
                            - 1.0/6.0 * dt * dt * dt * skew_alpha;  // dalpha/dn_ang_jerk

        // CONST_ACC: deterministic constant-a / constant-omega prior.
        // Scale the WNOJ blocks by a tiny floor to keep P positive definite.
        if (prior_type == PriorType::CONST_ACC)
            G *= q_floor_scale;

        // Continuous-density calibration: Var(a) growth = Q_step·dt² →
        // Q_step = q_jerk/dt (equals legacy Q_cfg at dt = q_ref_dt).
        if (q_continuous) G *= sqrt(q_ref_dt / dt);

        return G;
    }
};

#endif
