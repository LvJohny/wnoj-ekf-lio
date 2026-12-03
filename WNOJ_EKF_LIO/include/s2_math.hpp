#ifndef S2_MATH_HPP
#define S2_MATH_HPP

// S2 manifold mathematical utilities for gravity estimation.
//
// S2 = { g ∈ R³ | ||g|| = G }  (2-DOF direction on a sphere)
// Tangent space at g: { v ∈ R³ | v ⊥ g }  (2D plane)
// Basis B (3×2): two orthonormal vectors perpendicular to g
//
// Reference: s2_gravity_demo.py, FAST-LIO IKFoM S2.hpp

#include <Eigen/Dense>
#include "so3_math.h"

namespace s2 {

// Compute 3×2 tangent space basis B at point g on S2.
// Columns B = [e1, e2] are orthonormal and perpendicular to g.
// Method: pick the axis least aligned with g, cross-product to get e1, then e2 = gn × e1.
inline Eigen::Matrix<double, 3, 2> compute_basis(const V3D &g) {
    V3D gn = g.normalized();
    // Pick least-aligned axis for numerical stability
    V3D ref;
    if (std::abs(gn(0)) < 0.9) {
        ref = V3D(1.0, 0.0, 0.0);
    } else {
        ref = V3D(0.0, 1.0, 0.0);
    }
    V3D e1 = gn.cross(ref);
    e1.normalize();
    V3D e2 = gn.cross(e1);
    e2.normalize();
    Eigen::Matrix<double, 3, 2> B;
    B.col(0) = e1;
    B.col(1) = e2;
    return B;
}

// S2 retraction: g_new = Exp(B * delta_2d) * g
// This is the boxplus operation on S2: g ⊞ δ = Exp(B·δ) * g
// Corresponds to IKFoM S2.hpp boxplus (line 136).
inline V3D retract(const V3D &g, const Eigen::Matrix<double, 2, 1> &delta_2d) {
    Eigen::Matrix<double, 3, 2> B = compute_basis(g);
    V3D u = B * delta_2d;  // lift to 3D rotation axis
    double theta = u.norm();
    if (theta < 1e-12) return g;
    return Exp(u) * g;
}

// S2 Jacobian: dg/d(delta) evaluated at delta=0.
// Returns -skew(g) * B   (simplified form when δ=0)
// Corresponds to IKFoM S2.hpp S2_Mx at δ=0 (line 266).
inline Eigen::Matrix<double, 3, 2> jacobian_dg_ddelta(const V3D &g) {
    return (-skew_sym_mat(g)) * compute_basis(g);
}

}  // namespace s2

#endif
