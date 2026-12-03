#ifndef SO3_MATH_H
#define SO3_MATH_H

#include <math.h>
#include <Eigen/Core>

#define SKEW_SYM_MATRX(v) 0.0,-v[2],v[1],v[2],0.0,-v[0],-v[1],v[0],0.0

template<typename T>
Eigen::Matrix<T, 3, 3> skew_sym_mat(const Eigen::Matrix<T, 3, 1> &v)
{
    Eigen::Matrix<T, 3, 3> m;
    m << 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0;
    return m;
}

template<typename T>
Eigen::Matrix<T, 3, 3> Exp(const Eigen::Matrix<T, 3, 1> &ang)
{
    T ang_norm = ang.norm();
    Eigen::Matrix<T, 3, 3> Eye3 = Eigen::Matrix<T, 3, 3>::Identity();
    if (ang_norm > 0.0000001)
    {
        Eigen::Matrix<T, 3, 1> r_axis = ang / ang_norm;
        Eigen::Matrix<T, 3, 3> K;
        K << SKEW_SYM_MATRX(r_axis);
        return Eye3 + std::sin(ang_norm) * K + (1.0 - std::cos(ang_norm)) * K * K;
    }
    else { return Eye3; }
}

template<typename T>
Eigen::Matrix<T, 3, 1> Log(const Eigen::Matrix<T, 3, 3> &R)
{
    T theta = (R.trace() > 3.0 - 1e-6) ? 0.0 : std::acos(0.5 * (R.trace() - 1));
    Eigen::Matrix<T, 3, 1> K(R(2,1) - R(1,2), R(0,2) - R(2,0), R(1,0) - R(0,1));
    return (std::abs(theta) < 0.001) ? (0.5 * K) : (0.5 * theta / std::sin(theta) * K);
}

// --- SO(3) Right Jacobian and its inverse ---

template<typename T>
Eigen::Matrix<T, 3, 3> right_jacobian_SO3(const Eigen::Matrix<T, 3, 1> &phi)
{
    T theta = phi.norm();
    if (theta < 1e-8)
        return Eigen::Matrix<T, 3, 3>::Identity();
    Eigen::Matrix<T, 3, 1> a = phi / theta;
    Eigen::Matrix<T, 3, 3> hat_a = skew_sym_mat(a);
    T A = std::sin(theta) / theta;
    T B = (1.0 - std::cos(theta)) / theta;
    return A * Eigen::Matrix<T, 3, 3>::Identity()
         + (1.0 - A) * (a * a.transpose())
         - B * hat_a;
}

template<typename T>
Eigen::Matrix<T, 3, 3> right_jacobian_SO3_inv(const Eigen::Matrix<T, 3, 1> &phi)
{
    T theta = phi.norm();
    if (theta < 1e-8)
        return Eigen::Matrix<T, 3, 3>::Identity()
             + 0.5 * skew_sym_mat(phi);  // first-order: I + phi^/2
    Eigen::Matrix<T, 3, 1> a = phi / theta;
    Eigen::Matrix<T, 3, 3> hat_a = skew_sym_mat(a);
    T half_theta = 0.5 * theta;
    T cot_half = std::cos(half_theta) / std::sin(half_theta);
    T coeff = half_theta * cot_half;  // (theta/2)*cot(theta/2)
    return coeff * Eigen::Matrix<T, 3, 3>::Identity()
         + (1.0 - coeff) * (a * a.transpose())
         + half_theta * hat_a;
}

template<typename T>
Eigen::Matrix<T, 3, 1> RotMtoEuler(const Eigen::Matrix<T, 3, 3> &rot)
{
    T sy = sqrt(rot(0,0)*rot(0,0) + rot(1,0)*rot(1,0));
    bool singular = sy < 1e-6;
    T x, y, z;
    if (!singular) {
        x = atan2(rot(2, 1), rot(2, 2));
        y = atan2(-rot(2, 0), sy);
        z = atan2(rot(1, 0), rot(0, 0));
    } else {
        x = atan2(-rot(1, 2), rot(1, 1));
        y = atan2(-rot(2, 0), sy);
        z = 0;
    }
    return Eigen::Matrix<T, 3, 1>(x, y, z);
}

#endif
