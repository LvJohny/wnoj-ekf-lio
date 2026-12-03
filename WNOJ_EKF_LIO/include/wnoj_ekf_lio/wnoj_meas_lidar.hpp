#ifndef WNOJ_MEAS_LIDAR_HPP
#define WNOJ_MEAS_LIDAR_HPP

#include <Eigen/Dense>
#include <vector>
#include <omp.h>
#include "common_lib.h"
#include "wnoj_state.hpp"
#include "ikd-Tree/ikd_Tree.h"

using namespace Eigen;

// LiDAR point-to-plane measurement model.
// Reuses FAST-LIO's ikd-Tree nearest-neighbour search and plane fitting (esti_plane).
// Also saves Nearest_Points for ALL input points (needed by map_incremental).
//
// Optimisation: when do_search=false, skips the expensive ikd-tree search + plane
// fitting and reuses cached geometry from the previous search iteration. This
// matches FAST-LIO's converge-gated re-linearisation pattern.
//
// State order: [p(3), v(3), a(3), phi(3), omega(3), alpha(3)]

struct LiDARPlaneMeasurement {
    double R_noise = 0.001;  // per-point measurement noise variance

    // ---- Cached geometry from last search (constant across EKF iterations) ----
    // Valid only when cache_valid == true.
    bool              cache_valid = false;
    vector<PointVector> cached_all_nearest;  // nearest_points for ALL N points
    vector<int>         cached_valid_idx;    // original cloud indices of effective pts
    vector<V3D>         cached_normals;      // plane normal n (world frame)
    vector<double>      cached_d_vals;       // plane offset d: n·x + d = 0

    // Compute residual and Jacobian for a dewarped point cloud.
    //
    // do_search = true  → full ikd-tree search + plane fit (OpenMP parallel),
    //                     cache geometry for subsequent no-search calls.
    // do_search = false → skip search, reuse cached normals/d/nearest_points,
    //                     re-evaluate residual & Jacobian with updated state.
    //
    // nearest_points: populated for ALL N points (for map_incremental).
    // Returns number of effective points.
    int compute(const WNOJState &s,
                const PointCloudXYZI &cloud_body,
                KD_TREE<PointType> &ikdtree,
                bool flg_EKF_inited,
                VectorXd &residual,
                MatrixXd &H,
                vector<bool> &point_selected,
                vector<PointVector> &nearest_points,
                bool do_search)
    {
        int N = cloud_body.points.size();
        nearest_points.resize(N);
        if (N == 0) {
            residual.resize(0); H.resize(0, WNOJ_DIM);
            return 0;
        }

        point_selected.assign(N, false);
        M3D Jr = right_jacobian_SO3(s.phi);
        V3D pos = s.p;
        M3D Rot = s.R;

        if (do_search) {
            // ================================================================
            // FULL SEARCH: ikd-tree + plane fit → OpenMP parallel (like FAST-LIO)
            // ================================================================

            // Thread-safe per-point arrays.
            // vector<char> instead of vector<bool>: vector<bool> is a packed
            // bitset with data races on concurrent writes from OpenMP threads.
            vector<char> local_sel(N, 0);
            // Plane params per point (thread-safe: each thread writes own index)
            vector<float> plane_nx(N), plane_ny(N), plane_nz(N), plane_d(N);

            #pragma omp parallel for
            for (int i = 0; i < N; i++) {
                const auto &pt_body = cloud_body.points[i];
                V3D z_body(pt_body.x, pt_body.y, pt_body.z);
                V3D p_w = Rot * z_body + pos;

                PointType pt_world;
                pt_world.x = p_w(0);
                pt_world.y = p_w(1);
                pt_world.z = p_w(2);

                // Search ikd-Tree (read-only, thread-safe)
                vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
                ikdtree.Nearest_Search(pt_world, NUM_MATCH_POINTS,
                                       nearest_points[i], pointSearchSqDis);

                if (nearest_points[i].size() < NUM_MATCH_POINTS) continue;
                if (pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5.0) continue;

                VF(4) pabcd;
                if (!esti_plane(pabcd, nearest_points[i], 0.1f)) continue;

                float pd2 = pabcd(0) * pt_world.x + pabcd(1) * pt_world.y
                          + pabcd(2) * pt_world.z + pabcd(3);
                float s = 1.0f - 0.9f * fabs(pd2) / sqrt(z_body.norm());
                if (s <= 0.9) continue;

                local_sel[i] = 1;
                plane_nx[i] = pabcd(0);
                plane_ny[i] = pabcd(1);
                plane_nz[i] = pabcd(2);
                plane_d[i]  = pabcd(3);
            }

            // ---- Sequential: collect results + cache geometry ----
            cached_valid_idx.clear(); cached_valid_idx.reserve(N);
            cached_normals.clear();   cached_normals.reserve(N);
            cached_d_vals.clear();    cached_d_vals.reserve(N);
            vector<int> valid_idx;    valid_idx.reserve(N);

            for (int i = 0; i < N; i++) {
                if (local_sel[i]) {
                    point_selected[i] = true;
                    valid_idx.push_back(i);
                    cached_valid_idx.push_back(i);
                    cached_normals.push_back(V3D(plane_nx[i], plane_ny[i], plane_nz[i]));
                    cached_d_vals.push_back(plane_d[i]);
                }
            }
            cached_all_nearest = nearest_points;
            cache_valid = true;

            int M = valid_idx.size();
            if (M == 0) {
                residual.resize(0); H.resize(0, WNOJ_DIM);
                return 0;
            }

            // ---- Build residual and H (single-threaded, lightweight) ----
            residual.resize(M);
            H.resize(M, WNOJ_DIM); H.setZero();

            for (int k = 0; k < M; k++) {
                int i = valid_idx[k];
                const auto &pt_body = cloud_body.points[i];
                V3D z_body(pt_body.x, pt_body.y, pt_body.z);
                const V3D &n = cached_normals[k];

                V3D p_w = Rot * z_body + pos;
                double pd2 = n.dot(p_w) + cached_d_vals[k];
                residual(k) = -pd2;

                H.block<1,3>(k, 0) = n.transpose();
                H.block<1,3>(k, 9) = (-n.transpose() * Rot * skew_sym_mat(z_body) * Jr);
            }

            return M;

        } else {
            // ================================================================
            // FAST RE-LINEARISATION: skip ikd-tree search + plane fit.
            // Reuse cached geometry, recompute residual & H with updated state.
            // ================================================================
            if (!cache_valid) {
                // Fallback: no cached data, do full search
                return compute(s, cloud_body, ikdtree, flg_EKF_inited,
                               residual, H, point_selected, nearest_points, true);
            }

            int M_cached = cached_valid_idx.size();
            if (M_cached == 0) {
                residual.resize(0); H.resize(0, WNOJ_DIM);
                return 0;
            }

            // Restore nearest_points from cache (needed by map_incremental)
            nearest_points = cached_all_nearest;

            // Re-validate: recompute pd2 with updated state,
            // rebuild selected set (some points may drop out)
            vector<int> new_valid_idx; new_valid_idx.reserve(M_cached);
            vector<V3D> new_normals;   new_normals.reserve(M_cached);
            vector<double> new_d_vals; new_d_vals.reserve(M_cached);

            for (int k = 0; k < M_cached; k++) {
                int i = cached_valid_idx[k];
                const auto &pt_body = cloud_body.points[i];
                V3D z_body(pt_body.x, pt_body.y, pt_body.z);
                const V3D &n = cached_normals[k];

                V3D p_w = Rot * z_body + pos;
                double pd2 = n.dot(p_w) + cached_d_vals[k];
                float s = 1.0f - 0.9f * fabs(pd2) / sqrt(z_body.norm());
                if (s > 0.9) {
                    point_selected[i] = true;
                    new_valid_idx.push_back(i);
                    new_normals.push_back(n);
                    new_d_vals.push_back(cached_d_vals[k]);
                }
            }

            int M = new_valid_idx.size();
            if (M == 0) {
                residual.resize(0); H.resize(0, WNOJ_DIM);
                return 0;
            }

            // ---- Build residual and H ----
            residual.resize(M);
            H.resize(M, WNOJ_DIM); H.setZero();

            for (int k = 0; k < M; k++) {
                int i = new_valid_idx[k];
                const auto &pt_body = cloud_body.points[i];
                V3D z_body(pt_body.x, pt_body.y, pt_body.z);
                const V3D &n = new_normals[k];

                V3D p_w = Rot * z_body + pos;
                double pd2 = n.dot(p_w) + new_d_vals[k];
                residual(k) = -pd2;

                H.block<1,3>(k, 0) = n.transpose();
                H.block<1,3>(k, 9) = (-n.transpose() * Rot * skew_sym_mat(z_body) * Jr);
            }

            return M;
        }
    }
};

#endif
