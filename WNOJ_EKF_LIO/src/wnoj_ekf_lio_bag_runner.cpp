// WNOJ-EKF LiDAR-Inertial Odometry — rosbag runner
// Offline runner: reads lidar + IMU directly from a ROS1 .bag, runs the same
// WNOJ-EKF pipeline as wnoj_ekf_lio_runner (all estimation, mapping, logging
// and timing logic is kept identical; only the data source differs).
//
// Bag input (topics from JSON config, auto-detected when unset):
//   IMU   : sensor_msgs/Imu
//   Lidar : livox_ros_driver/CustomMsg  OR  sensor_msgs/PointCloud2
//           (per-point time field named t / time / timestamp, FLOAT32)
//
// Coordinate conventions (converted to FLU at load, configurable):
//   IMU   imu_convention "frd" (default): FRD -> FLU via (x, -y, -z)  [VectorNav]
//                    "flu"          : identity                        [Livox built-in IMU, VIRAL]
//         accel_input_unit "ms2" (default) | "g" (x G_m_s2)            [TIERS/Avia]
//   Lidar lidar_type "racing" (default): URF -> FLU via (z, -y, x)    [racing bags]
//                    "livox"         : identity (x fwd, y left, z up) [TIERS/Avia CustomMsg]
//                    "ouster"        : identity (x fwd, y left, z up) [VIRAL PointCloud2]
//
// Timing conventions:
//   PointCloud2 : absolute point time = header + t (unit auto-detected)
//   CustomMsg   : absolute point time = timebase + offset_time * 1e-9 (spec-fixed)
//
// The bag is read in two sequential passes (no threads): pass 1 loads all IMU
// messages into memory (same layout as the .bin runner's imu.bin), pass 2
// streams LiDAR scans one frame at a time (same lazy semantics as the .bin
// runner's per-file reads).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include <csignal>
#include <boost/filesystem.hpp>
#include <boost/make_shared.hpp>

#include <Eigen/Dense>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>

#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <livox_ros_driver/CustomMsg.h>

#include "common_lib.h"
#include "ikd-Tree/ikd_Tree.h"
#include "wnoj_ekf_lio/wnoj_state.hpp"
#include "wnoj_ekf_lio/wnoj_meas_imu.hpp"
#include "wnoj_ekf_lio/wnoj_meas_lidar.hpp"
#include "wnoj_ekf_lio/wnoj_aug_state.hpp"
#include "json.hpp"

using namespace std;
using namespace Eigen;
using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Data types + JSON config loader
// ---------------------------------------------------------------------------

// IMU sample as consumed by the EKF loop. NOTE: angular velocity and
// acceleration are stored ALREADY IN FLU (the FRD->FLU / unit conversion is
// applied at load time), so every consumer below uses the fields as-is —
// numerically identical to the .bin runner for the default "frd" convention.
#pragma pack(push, 1)
struct ImuBinaryEntry {
    int64_t ts_ns;
    double  ang_vel_x, ang_vel_y, ang_vel_z;
    double  acc_x, acc_y, acc_z;
};
#pragma pack(pop)


struct Config {
    string bag_path, lidar_topic, imu_topic, output_dir;
    string bag_output_dir;              // optional bag-runner output (else derived from bag_path)
    bool   output_dir_from_cli = false; // --output_dir overrides JSON-derived default
    bool   is_bin_config = false;       // loaded JSON is a .bin runner config (lidar_dir/imu_path)
    // Load-time conversions (defaults reproduce the .bin runner exactly)
    string imu_convention  = "frd";   // "frd": (x,-y,-z) | "flu": identity
    string accel_input_unit= "ms2";   // "ms2" | "g"  (raw bag accelerometer unit)
    // Lidar type: frame convention of the RAW points read from the bag.
    //   "racing" (default): racing platform driver frame (URF layout),
    //                       FLU = (z, -y, x)
    //   "livox"  : standard Livox frame (x fwd, y left, z up) = FLU, identity
    //   "ouster" : Ouster OS frame (x fwd, y left, z up) = FLU, identity
    //   ("urf" aliases "racing"; "flu"/"identity" are identity.)
    string lidar_type      = "racing";
    int    point_filter_num = 2;
    double blind           = 2.0;
    int    max_scans       = 0;
    int    skip_scans      = 0;
    bool   pcd_save_en     = true;
    // Process noise
    double Q_xy_jerk      = 400.0;
    double Q_z_jerk       = 1000.0;
    double Q_ang_xy_jerk  = 4.0;
    double Q_ang_z_jerk   = 4.0;
    // Motion prior type: "wnoj" | "wnoa" | "const_acc"  (ablation, reviewer R1.1)
    string prior_type     = "wnoj";
    double q_floor_scale  = 1e-6;   // const_acc: numerical noise-floor scale
    // Process-noise discretization: "continuous" (default; spectral-density
    // semantics, step-size independent) | "per_step_legacy" (v1.0 semantics,
    // reproduces frozen racing runs). See WNOJState members.
    string q_semantics    = "continuous";
    double q_ref_dt       = 0.005;  // reference step for legacy-value calibration
    // WNOA process noise (per-step variance semantics at IMU cadence).
    // Negative values auto-derive from the jerk params: Q_acc = Q_jerk * dt0^2
    // with dt0 = 0.01 s, matching the WNOJ Var(a) growth at that cadence.
    double Q_xy_acc       = -1.0;
    double Q_z_acc        = -1.0;
    double Q_ang_xy_acc   = -1.0;
    double Q_ang_z_acc    = -1.0;
    // IMU measurement noise
    double imu_acc_xy_var = 0.001;
    double imu_acc_z_var  = 0.001;
    double imu_gyro_xy_var = 0.00001;
    double imu_gyro_z_var  = 0.00001;
    // LiDAR measurement noise
    double lidar_R_noise  = 0.001;
    // IMU configuration (gravity estimation enabled automatically)
    bool   imu_enabled    = true;
    double grav_init_cov  = 4.0;
    // IMU bias estimation
    bool   bias_est      = false;
    double Q_ba          = 1e-4;
    double Q_bg          = 1e-6;
    double bias_ba_cov   = 0.01;
    double bias_bg_cov   = 0.0001;
    // IMU-LiDAR extrinsic estimation
    bool   ext_est        = false;
    // Fixed extrinsic compensation (lever arm in IMU residual/H, not in state)
    bool   ext_fixed_en   = false;
    vector<double> imu_ext_R = {1,0,0, 0,1,0, 0,0,1};  // 3×3 row-major
    vector<double> imu_ext_p = {0, 0, 0};
    double imu_ext_R_cov  = 0.0001;
    double imu_ext_p_cov  = 0.0001;
    // LiDAR update
    int    lidar_max_iter     = 3;
    double loop_rate     = 200.0;    // DEPRECATED: chronological event loop ignores it
    bool   dewarp_en     = true;     // enable point cloud dewarping
    // Per-point time handling (sub-object "lidar_time", shared config file):
    //   - livox CustomMsg: offset_time is ns from timebase by message
    //     definition; this section is ignored.
    //   - PointCloud2: the t unit (sec/ms/us/ns) is AUTO-DETECTED from the
    //     data magnitude (largest scale whose scan span is <= 10 s), so the
    //     same config serves both the .bin runner (sec) and raw bags (ns).
    //     Absolute point time = header + t in every convention.
    bool   lt_sort_by_time = true;   // sort points by t (Ouster order is non-monotonic)
    // VIRAL parity options (reproduce viral_to_bin.py's stream exactly):
    //   lt_drop_t_zero     : exclude points whose raw t offset is exactly 0
    //   lt_decimate_sorted : sort by t BEFORE blind/decimation (matches
    //                        converters that store t-sorted .bin, e.g. VIRAL;
    //                        leave false for raw-order data like racing)
    bool   lt_drop_t_zero      = false;
    bool   lt_decimate_sorted  = false;
    // Mapping
    double filter_size_surf = 0.5;
    double filter_size_map  = 0.5;
    double cube_len         = 200.0;
    double det_range        = 300.0;
};

#define LOAD_JSON_FIELD(cfg, j, key) if (j.contains(#key)) cfg.key = j[#key].get<decltype(cfg.key)>()

void load_config_json(Config &cfg, const string &path) {
    ifstream f(path);
    if (!f) { fprintf(stderr, "WARN: cannot open config %s, using defaults\n", path.c_str()); return; }
    json j = json::parse(f);
    cfg.is_bin_config = j.contains("lidar_dir") || j.contains("imu_path");
    LOAD_JSON_FIELD(cfg, j, bag_path);
    LOAD_JSON_FIELD(cfg, j, lidar_topic);
    LOAD_JSON_FIELD(cfg, j, imu_topic);
    LOAD_JSON_FIELD(cfg, j, bag_output_dir);
    LOAD_JSON_FIELD(cfg, j, imu_convention);
    LOAD_JSON_FIELD(cfg, j, accel_input_unit);
    if (!j.contains("accel_input_unit") && j.contains("imu_acc_unit"))   // legacy alias
        cfg.accel_input_unit = j["imu_acc_unit"].get<string>();
    LOAD_JSON_FIELD(cfg, j, lidar_type);
    LOAD_JSON_FIELD(cfg, j, point_filter_num);
    LOAD_JSON_FIELD(cfg, j, blind);
    LOAD_JSON_FIELD(cfg, j, max_scans);
    LOAD_JSON_FIELD(cfg, j, skip_scans);
    LOAD_JSON_FIELD(cfg, j, pcd_save_en);
    LOAD_JSON_FIELD(cfg, j, Q_xy_jerk);
    LOAD_JSON_FIELD(cfg, j, Q_z_jerk);
    LOAD_JSON_FIELD(cfg, j, Q_ang_xy_jerk);
    LOAD_JSON_FIELD(cfg, j, Q_ang_z_jerk);
    LOAD_JSON_FIELD(cfg, j, prior_type);
    LOAD_JSON_FIELD(cfg, j, q_floor_scale);
    LOAD_JSON_FIELD(cfg, j, q_semantics);
    LOAD_JSON_FIELD(cfg, j, q_ref_dt);
    LOAD_JSON_FIELD(cfg, j, Q_xy_acc);
    LOAD_JSON_FIELD(cfg, j, Q_z_acc);
    LOAD_JSON_FIELD(cfg, j, Q_ang_xy_acc);
    LOAD_JSON_FIELD(cfg, j, Q_ang_z_acc);
    LOAD_JSON_FIELD(cfg, j, imu_acc_xy_var);
    LOAD_JSON_FIELD(cfg, j, imu_acc_z_var);
    LOAD_JSON_FIELD(cfg, j, imu_gyro_xy_var);
    LOAD_JSON_FIELD(cfg, j, imu_gyro_z_var);
    LOAD_JSON_FIELD(cfg, j, lidar_R_noise);
    LOAD_JSON_FIELD(cfg, j, imu_enabled);
    LOAD_JSON_FIELD(cfg, j, grav_init_cov);
    LOAD_JSON_FIELD(cfg, j, bias_est);
    LOAD_JSON_FIELD(cfg, j, Q_ba);
    LOAD_JSON_FIELD(cfg, j, Q_bg);
    LOAD_JSON_FIELD(cfg, j, bias_ba_cov);
    LOAD_JSON_FIELD(cfg, j, bias_bg_cov);
    LOAD_JSON_FIELD(cfg, j, ext_est);
    LOAD_JSON_FIELD(cfg, j, ext_fixed_en);
    LOAD_JSON_FIELD(cfg, j, imu_ext_R);
    LOAD_JSON_FIELD(cfg, j, imu_ext_p);
    LOAD_JSON_FIELD(cfg, j, imu_ext_R_cov);
    LOAD_JSON_FIELD(cfg, j, imu_ext_p_cov);
    LOAD_JSON_FIELD(cfg, j, filter_size_surf);
    LOAD_JSON_FIELD(cfg, j, filter_size_map);
    LOAD_JSON_FIELD(cfg, j, cube_len);
    LOAD_JSON_FIELD(cfg, j, det_range);
    LOAD_JSON_FIELD(cfg, j, lidar_max_iter);
    LOAD_JSON_FIELD(cfg, j, loop_rate);
    LOAD_JSON_FIELD(cfg, j, dewarp_en);
    if (j.contains("lidar_time")) {
        const json &lt = j["lidar_time"];
        LOAD_JSON_FIELD(cfg, lt, lt_sort_by_time);
        LOAD_JSON_FIELD(cfg, lt, lt_drop_t_zero);
        LOAD_JSON_FIELD(cfg, lt, lt_decimate_sorted);
    }
    printf("Loaded config from %s\n", path.c_str());
    printf("Lidar time interface: sort=%d (PC2 t unit auto-detected; "
           "CustomMsg fixed ns from timebase)\n", (int)cfg.lt_sort_by_time);
}

// ---------------------------------------------------------------------------
// Global EKF, map, filters
// ---------------------------------------------------------------------------

WNOJState            g_state;
IMUMeasurement        g_imu_meas;
LiDARPlaneMeasurement g_lidar_meas;
AugmentedState        g_aug_state(g_state);
KD_TREE<PointType>    g_ikdtree;
pcl::VoxelGrid<PointType> g_downsize_surf;
pcl::VoxelGrid<PointType> g_downsize_map;

PointCloudXYZI::Ptr g_feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr g_feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr g_feats_down_world(new PointCloudXYZI());

double g_first_lidar_time = 0;
bool   g_flg_exit = false;
int    g_frame_num = 0;

// Time log accumulators (reset per LiDAR frame)
double g_t_imu_acc       = 0.0;  // cumulated IMU update time in this LiDAR interval
double g_t_predict_acc   = 0.0;  // cumulated predict time in this LiDAR interval
int    g_n_imu_updates   = 0;    // number of IMU updates in this LiDAR interval
double g_t_lidar_begin_wall = 0.0;  // wall clock when this LiDAR frame began processing
// Per-LiDAR timing breakdown
double g_t_dewarp          = 0.0;
double g_t_downsample      = 0.0;
double g_t_lidar_update    = 0.0;
double g_t_map_incremental = 0.0;
double g_t_read_lidar      = 0.0;  // bag read time (I/O)
int    g_add_point_size    = 0;

// Time-handling diagnostics (printed once at exit; all should stay 0 after
// the v1.1 chronological-loop/time fixes — see HANDOVER1-R1 findings).
long g_cnt_pt_time_regression = 0;  // intra-frame point-time decreases before sorting
long g_cnt_dewarp_extrap      = 0;  // dewarp lookups clamped to history bounds
long g_cnt_nonfinite_pts      = 0;  // bag points dropped for NaN/Inf coordinates

void sig_handler(int) { g_flg_exit = true; }

const float MOV_THRESHOLD = 1.5f;
BoxPointType g_local_map_box;
bool g_local_map_init = false;

// ---------------------------------------------------------------------------
// Map management (restored from FAST-LIO, adapted for WNOJ state)
// ---------------------------------------------------------------------------

// WNOJ-specific pointBodyToWorld (no extrinsic — both LiDAR and IMU already in FLU)
inline void pointBodyToWorld(const PointType *pi, PointType *po) {
    V3D pb(pi->x, pi->y, pi->z);
    V3D pw = g_state.R * pb + g_state.p;
    po->x = pw(0); po->y = pw(1); po->z = pw(2);
    po->intensity = pi->intensity;
}

vector<BoxPointType> g_cub_needrm;

void points_cache_collect() {
    PointVector pts;
    g_ikdtree.acquire_removed_points(pts);
}

void lasermap_fov_segment(const V3D &pos_lid, double cube_len, double det_range) {
    static V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0f, 0.0f);
    static V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0f, 0.0f);
    V3D xb(XAxisPoint_body[0], XAxisPoint_body[1], XAxisPoint_body[2]);
    V3D xw = g_state.R * xb + g_state.p;
    XAxisPoint_world = V3F(xw(0), xw(1), xw(2));

    g_cub_needrm.clear();
    if (!g_local_map_init) {
        for (int i = 0; i < 3; i++) {
            g_local_map_box.vertex_min[i] = pos_lid(i) - cube_len / 2.0;
            g_local_map_box.vertex_max[i] = pos_lid(i) + cube_len / 2.0;
        }
        g_local_map_init = true;
        return;
    }

    float dist[3][2]; bool need_move = false;
    for (int i = 0; i < 3; i++) {
        dist[i][0] = fabs(pos_lid(i) - g_local_map_box.vertex_min[i]);
        dist[i][1] = fabs(pos_lid(i) - g_local_map_box.vertex_max[i]);
        if (dist[i][0] <= MOV_THRESHOLD * det_range || dist[i][1] <= MOV_THRESHOLD * det_range) need_move = true;
    }
    if (!need_move) return;

    BoxPointType NewBox = g_local_map_box;
    float mov_dist = max((float)((cube_len - 2.0*MOV_THRESHOLD*det_range)*0.5*0.9),
                         (float)(det_range*(MOV_THRESHOLD-1.0)));
    for (int i = 0; i < 3; i++) {
        BoxPointType tmp = g_local_map_box;
        if (dist[i][0] <= MOV_THRESHOLD * det_range) {
            NewBox.vertex_max[i] -= mov_dist; NewBox.vertex_min[i] -= mov_dist;
            tmp.vertex_min[i] = g_local_map_box.vertex_max[i] - mov_dist;
            g_cub_needrm.push_back(tmp);
        } else if (dist[i][1] <= MOV_THRESHOLD * det_range) {
            NewBox.vertex_max[i] += mov_dist; NewBox.vertex_min[i] += mov_dist;
            tmp.vertex_max[i] = g_local_map_box.vertex_min[i] + mov_dist;
            g_cub_needrm.push_back(tmp);
        }
    }
    g_local_map_box = NewBox;
    points_cache_collect();
    if (!g_cub_needrm.empty()) g_ikdtree.Delete_Point_Boxes(g_cub_needrm);
}

void map_incremental(const vector<PointVector> &Nearest_Points, int feats_sz,
                     bool flg_EKF_inited, double filter_size_map_min) {
    PointVector to_add, no_down;
    to_add.reserve(feats_sz); no_down.reserve(feats_sz);
    g_feats_down_world->resize(feats_sz);

    for (int i = 0; i < feats_sz; i++) {
        pointBodyToWorld(&(g_feats_down_body->points[i]), &(g_feats_down_world->points[i]));

        if (!Nearest_Points[i].empty() && flg_EKF_inited) {
            const auto &near = Nearest_Points[i];
            bool need = true;
            PointType mid;
            mid.x = floor(g_feats_down_world->points[i].x / filter_size_map_min) * filter_size_map_min + 0.5f * filter_size_map_min;
            mid.y = floor(g_feats_down_world->points[i].y / filter_size_map_min) * filter_size_map_min + 0.5f * filter_size_map_min;
            mid.z = floor(g_feats_down_world->points[i].z / filter_size_map_min) * filter_size_map_min + 0.5f * filter_size_map_min;
            float d = calc_dist(g_feats_down_world->points[i], mid);
            if (fabs(near[0].x - mid.x) > 0.5f * filter_size_map_min &&
                fabs(near[0].y - mid.y) > 0.5f * filter_size_map_min &&
                fabs(near[0].z - mid.z) > 0.5f * filter_size_map_min) {
                no_down.push_back(g_feats_down_world->points[i]); continue;
            }
            for (size_t j = 0; j < near.size() && j < NUM_MATCH_POINTS; j++) {
                if (calc_dist(near[j], mid) < d) { need = false; break; }
            }
            if (need) to_add.push_back(g_feats_down_world->points[i]);
        } else {
            to_add.push_back(g_feats_down_world->points[i]);
        }
    }
    g_ikdtree.Add_Points(to_add, true);
    g_ikdtree.Add_Points(no_down, false);
}

// ---------------------------------------------------------------------------
// LiDAR dewarping: use WNOJ state history
// ---------------------------------------------------------------------------

PointCloudXYZI::Ptr dewarp_scan(const PointCloudXYZI::Ptr &raw_cloud,
                                 double lidar_end_time,
                                 const vector<WNOJState> &state_hist,
                                 const vector<double> &state_times,
                                 const WNOJState &state_end)
{
    auto dewarped = boost::make_shared<PointCloudXYZI>();
    dewarped->resize(raw_cloud->points.size());

    size_t N = raw_cloud->points.size();
    if (state_times.empty()) return raw_cloud;

    const double t_hist_lo = state_times.front();
    const double t_hist_hi = state_times.back();

    for (size_t i = 0; i < N; i++) {
        const auto &pt = raw_cloud->points[i];
        double t_pt = lidar_end_time + pt.curvature * 0.001;  // ms -> s

        V3D z_raw(pt.x, pt.y, pt.z);
        V3D p_w_est;
        M3D R_t;

        if (t_pt <= t_hist_lo || t_pt >= t_hist_hi) {
            // Reuse endpoint poses and count only points outside the history.
            if (t_pt < t_hist_lo || t_pt > t_hist_hi) g_cnt_dewarp_extrap++;
            const WNOJState &sk = (t_pt <= t_hist_lo) ? state_hist.front()
                                                      : state_hist.back();
            p_w_est = sk.p;
            R_t = sk.R;
        } else {
            // Bracketing interval [lo, hi] via binary search — valid for any
            // point ordering (points are normally pre-sorted by read_lidar_bin).
            size_t hi = (size_t)(upper_bound(state_times.begin(), state_times.end(), t_pt)
                                 - state_times.begin());
            size_t lo = hi - 1;
            const WNOJState &si = state_hist[lo];
            const WNOJState &sj = state_hist[hi];
            double ti = state_times[lo];
            double tj = state_times[hi];
            double dt_total = tj - ti;

            if (dt_total > 1e-12) {
                double ratio = (t_pt - ti) / dt_total;

                // Position: linear interpolation
                p_w_est = (1.0 - ratio) * si.p + ratio * sj.p;

                // Attitude: constant angular velocity  R_t = Ri * Exp(omega * dt)
                M3D R_rel = si.R.transpose() * sj.R;
                V3D omega_avg = Log(R_rel) / dt_total;
                V3D delta_rot = omega_avg * (t_pt - ti);
                R_t = si.R * Exp(delta_rot);
            } else {
                p_w_est = si.p;
                R_t = si.R;
            }
        }

        // Transform point to world using interpolated state, then to scan-end body frame
        V3D p_w = R_t * z_raw + p_w_est;
        V3D z_dew = state_end.R.transpose() * (p_w - state_end.p);

        dewarped->points[i].x = z_dew(0);
        dewarped->points[i].y = z_dew(1);
        dewarped->points[i].z = z_dew(2);
        dewarped->points[i].intensity = pt.intensity;
        dewarped->points[i].curvature = pt.curvature;
    }
    return dewarped;
}

// ---------------------------------------------------------------------------
// Data loading from ROS1 bag
// ---------------------------------------------------------------------------

// Message timestamp: header stamp when set, bag (receipt) time otherwise.
// Computed as sec + nsec*1e-9 (not toNSec()*1e-9) to match the .bin runner's
// header arithmetic bit-for-bit.
template <typename MsgT>
inline double msg_time_sec(const MsgT &msg, const ros::Time &bag_time) {
    if (msg->header.stamp.sec != 0 || msg->header.stamp.nsec != 0)
        return (double)msg->header.stamp.sec + (double)msg->header.stamp.nsec * 1e-9;
    return (double)bag_time.toNSec() * 1e-9;
}

// Pass 1: load the full IMU stream (converted to FLU at load; see
// ImuBinaryEntry). Numerically identical to the .bin runner's
// load_imu_binary() + FRD->FLU flip for the default "frd" convention.
vector<ImuBinaryEntry> load_imu_from_bag(rosbag::Bag &bag, const string &topic,
                                         const Config &cfg) {
    vector<ImuBinaryEntry> entries;
    const double acc_scale = (cfg.accel_input_unit == "g") ? G_m_s2 : 1.0;
    const bool flip = (cfg.imu_convention != "flu");   // "frd": (x, -y, -z)

    rosbag::View view(bag, rosbag::TopicQuery(topic));
    entries.reserve(view.size());
    for (const rosbag::MessageInstance &m : view) {
        sensor_msgs::ImuConstPtr imu = m.instantiate<sensor_msgs::Imu>();
        if (!imu) continue;

        ImuBinaryEntry e;
        // Exact ns (no double round-trip): header stamp when set, bag time else.
        uint64_t ns = imu->header.stamp.toNSec();
        if (ns == 0) ns = m.getTime().toNSec();
        e.ts_ns = (int64_t)ns;
        double gx = imu->angular_velocity.x;
        double gy = imu->angular_velocity.y;
        double gz = imu->angular_velocity.z;
        double ax = imu->linear_acceleration.x * acc_scale;
        double ay = imu->linear_acceleration.y * acc_scale;
        double az = imu->linear_acceleration.z * acc_scale;
        if (flip) { gy = -gy; gz = -gz; ay = -ay; az = -az; }
        e.ang_vel_x = gx; e.ang_vel_y = gy; e.ang_vel_z = gz;
        e.acc_x = ax; e.acc_y = ay; e.acc_z = az;

        if (!isfinite(ax) || !isfinite(ay) || !isfinite(az) ||
            !isfinite(gx) || !isfinite(gy) || !isfinite(gz))
            continue;  // drop corrupted samples

        entries.push_back(e);
    }
    printf("Loaded %zu IMU entries from topic %s (convention=%s acc_unit=%s)\n",
           entries.size(), topic.c_str(), cfg.imu_convention.c_str(),
           cfg.accel_input_unit.c_str());
    return entries;
}

// Topic auto-detection -------------------------------------------------------

struct BagTopics {
    vector<string> imu, pc2, custom;
};

BagTopics probe_bag_topics(rosbag::Bag &bag) {
    BagTopics t;
    rosbag::View view(bag);
    for (const rosbag::ConnectionInfo *con : view.getConnections()) {
        if (con->datatype == "sensor_msgs/Imu") t.imu.push_back(con->topic);
        else if (con->datatype == "sensor_msgs/PointCloud2") t.pc2.push_back(con->topic);
        else if (con->datatype == "livox_ros_driver/CustomMsg") t.custom.push_back(con->topic);
    }
    sort(t.imu.begin(), t.imu.end());
    sort(t.pc2.begin(), t.pc2.end());
    sort(t.custom.begin(), t.custom.end());
    return t;
}

// LiDAR scan streaming (pass 2) ----------------------------------------------

struct RawPoint { float x, y, z; double t; float intensity; };

// Lidar-type frame convention: true when the raw points are already in FLU
// (identity mapping); false for the racing/URF layout (FLU = (z, -y, x)).
inline bool lidar_type_is_flu(const Config &cfg) {
    return cfg.lidar_type == "livox" || cfg.lidar_type == "ouster" ||
           cfg.lidar_type == "flu"   || cfg.lidar_type == "identity";
}

// Optional pre-decimation stream conditioning (VIRAL parity with
// viral_to_bin.py): drop raw t==0 points, then optionally sort by t so the
// blind-zone filter + point decimation see the same order as a converter
// that stored t-sorted .bin files.
void precondition_scan(vector<RawPoint> &pts, const Config &cfg) {
    if (cfg.lt_drop_t_zero) {
        pts.erase(remove_if(pts.begin(), pts.end(),
                            [](const RawPoint &p) { return p.t == 0.0; }),
                  pts.end());
    }
    if (cfg.lt_decimate_sorted)
        stable_sort(pts.begin(), pts.end(),
                    [](const RawPoint &a, const RawPoint &b) { return a.t < b.t; });
}

// Shared post-processing — line-for-line the same logic as the .bin runner's
// read_lidar_bin() after its parse loop (filter bookkeeping happens in
// decimate_scan below, exactly as it happened inside the .bin parse loop).
bool finalize_scan(vector<RawPoint> &valid_pts, double header_time,
                   const Config &cfg,
                   PointCloudXYZI::Ptr &cloud, double &beg_t, double &end_t)
{
    if (valid_pts.empty()) {
        cloud->clear();
        return false;
    }

    double min_t = numeric_limits<double>::max();
    double max_t = numeric_limits<double>::lowest();
    for (const auto &p : valid_pts) {
        if (p.t < min_t) min_t = p.t;
        if (p.t > max_t) max_t = p.t;
    }

    // Unit guard: a real scan spans ≪ 10 s. A larger span means the
    // per-point t values are not a plausible time offset — every downstream
    // time would be garbage.
    if (max_t - min_t > 10.0) {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr,
                    "ERROR: frame span %.3g s is not a LiDAR scan — bad per-point "
                    "t values in [%.6g, %.6g]; scans dropped\n",
                    max_t - min_t, min_t, max_t);
            warned = true;
        }
        return false;
    }

    // Intra-frame time-order diagnostics (pre-sort): sensors such as Ouster
    // emit points per scan-line, so raw order is NOT time-monotonic.
    for (size_t i = 1; i < valid_pts.size(); i++)
        if (valid_pts[i].t < valid_pts[i - 1].t) g_cnt_pt_time_regression++;

    // Sort points by acquisition time so the dewarp pose-history lookup is
    // valid regardless of the sensor's firing order.
    if (cfg.lt_sort_by_time)
        stable_sort(valid_pts.begin(), valid_pts.end(),
                    [](const RawPoint &a, const RawPoint &b) { return a.t < b.t; });

    // Scan window from the DATA (not a hard-coded ±25 ms); absolute point
    // time = header + t regardless of where the header sits (start/mid).
    beg_t = header_time + min_t;
    end_t = header_time + max_t;

    // Build point cloud; curvature = point time in ms RELATIVE TO SCAN END
    // (≤ 0). dewarp_scan reconstructs t_pt = lidar_end_time + curvature*1e-3,
    // which is now exactly header + t.
    // "racing" (default): URF (Up/Right/Forward) -> FLU: FLU = (URF_z, -URF_y, URF_x)
    // "livox"/"ouster" : already FLU (identity)
    const bool flu = lidar_type_is_flu(cfg);
    cloud->resize(valid_pts.size());
    for (size_t i = 0; i < valid_pts.size(); i++) {
        auto &pt = cloud->points[i];
        if (flu) {
            pt.x =  valid_pts[i].x;
            pt.y =  valid_pts[i].y;
            pt.z =  valid_pts[i].z;
        } else {
            pt.x =  valid_pts[i].z;          // Forward = URF_z
            pt.y = -valid_pts[i].y;          // Left    = -URF_y
            pt.z =  valid_pts[i].x;          // Up      = URF_x
        }
        pt.intensity = valid_pts[i].intensity;
        pt.curvature = (float)((valid_pts[i].t - max_t) * 1000.0);
        pt.normal_x = 0;
        pt.normal_y = 0;
        pt.normal_z = 0;
    }
    return true;
}

// Common blind-zone / point decimation (kept-counter semantics copied from
// the .bin parse loop so identical data yields identical kept-point sets).
vector<RawPoint> decimate_scan(vector<RawPoint> &pts, const Config &cfg) {
    vector<RawPoint> valid_pts;
    valid_pts.reserve(pts.size() / cfg.point_filter_num);
    int kept = 0;
    const double blind_sq = cfg.blind * cfg.blind;
    for (const auto &p : pts) {
        if ((double)p.x * p.x + (double)p.y * p.y + (double)p.z * p.z < blind_sq) continue;
        if (kept % cfg.point_filter_num != 0) { kept++; continue; }
        kept++;
        valid_pts.push_back(p);
    }
    return valid_pts;
}

bool convert_custommsg(const rosbag::MessageInstance &m, const Config &cfg,
                       PointCloudXYZI::Ptr &cloud, double &beg_t, double &end_t)
{
    livox_ros_driver::CustomMsgConstPtr msg = m.instantiate<livox_ros_driver::CustomMsg>();
    if (!msg || msg->point_num == 0 || msg->points.empty()) { cloud->clear(); return false; }

    // timebase = scan start (device clock); offset_time = ns from timebase.
    uint64_t tb = msg->timebase;
    if (tb == 0) tb = msg->header.stamp.toNSec();
    if (tb == 0) tb = m.getTime().toNSec();
    double header_time = (double)tb * 1e-9;

    vector<RawPoint> pts;
    pts.reserve(msg->points.size());
    for (const auto &sp : msg->points) {
        RawPoint p{sp.x, sp.y, sp.z, (double)sp.offset_time * 1e-9, (float)sp.reflectivity};
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(p.t)) {
            g_cnt_nonfinite_pts++;
            continue;
        }
        pts.push_back(p);
    }
    precondition_scan(pts, cfg);
    vector<RawPoint> valid_pts = decimate_scan(pts, cfg);
    // CustomMsg header sits at scan start by definition (timebase).
    return finalize_scan(valid_pts, header_time, cfg, cloud, beg_t, end_t);
}

const sensor_msgs::PointField *find_pc2_field(const sensor_msgs::PointCloud2 &msg,
                                              initializer_list<const char *> names) {
    for (const char *nm : names)
        for (const auto &f : msg.fields)
            if (f.name == nm) return &f;
    return nullptr;
}

float pc2_intensity(const sensor_msgs::PointCloud2 &msg, const sensor_msgs::PointField *f,
                    const uint8_t *row) {
    if (!f) return 0.0f;
    const uint8_t *p = row + f->offset;
    switch (f->datatype) {
        case sensor_msgs::PointField::INT8:    return (float)(*(const int8_t *)p);
        case sensor_msgs::PointField::UINT8:   return (float)(*p);
        case sensor_msgs::PointField::INT16:   return (float)(*(const int16_t *)p);
        case sensor_msgs::PointField::UINT16:  return (float)(*(const uint16_t *)p);
        case sensor_msgs::PointField::INT32:   return (float)(*(const int32_t *)p);
        case sensor_msgs::PointField::UINT32:  return (float)(*(const uint32_t *)p);
        case sensor_msgs::PointField::FLOAT32: return *(const float *)p;
        case sensor_msgs::PointField::FLOAT64: return (float)(*(const double *)p);
        default: return 0.0f;
    }
}

bool convert_pointcloud2(const rosbag::MessageInstance &m, const Config &cfg,
                         PointCloudXYZI::Ptr &cloud, double &beg_t, double &end_t)
{
    sensor_msgs::PointCloud2ConstPtr msg = m.instantiate<sensor_msgs::PointCloud2>();
    if (!msg || msg->width == 0 || msg->height == 0 || msg->data.empty()) { cloud->clear(); return false; }

    const sensor_msgs::PointField *fx = find_pc2_field(*msg, {"x"});
    const sensor_msgs::PointField *fy = find_pc2_field(*msg, {"y"});
    const sensor_msgs::PointField *fz = find_pc2_field(*msg, {"z"});
    const sensor_msgs::PointField *ft = find_pc2_field(*msg, {"t", "time", "timestamp"});
    const sensor_msgs::PointField *fi = find_pc2_field(*msg, {"intensity", "reflectivity"});
    if (!fx || !fy || !fz) {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "WARN: PointCloud2 without x/y/z fields on %s\n", m.getTopic().c_str());
            warned = true;
        }
        cloud->clear();
        return false;
    }

    // Per-point time reader: FLOAT32 (most drivers) or UINT32/INT32
    // (VIRAL Ouster 't' is uint32 nanoseconds). Read RAW (unscaled); the
    // unit is auto-detected below so one config serves sec-unit .bin-style
    // data and ns-unit raw bags alike.
    auto read_t = [&](const uint8_t *pr) -> double {
        if (!ft) return 0.0;
        const uint8_t *p = pr + ft->offset;
        if (ft->datatype == sensor_msgs::PointField::FLOAT32)
            return (double)(*(const float *)p);
        if (ft->datatype == sensor_msgs::PointField::UINT32)
            return (double)(*(const uint32_t *)p);
        if (ft->datatype == sensor_msgs::PointField::INT32)
            return (double)(*(const int32_t *)p);
        return 0.0;
    };

    double header_time = msg_time_sec(msg, m.getTime());

    vector<RawPoint> pts;
    pts.reserve((size_t)msg->width * msg->height);

    for (uint32_t r = 0; r < msg->height; r++) {
        const uint8_t *row = msg->data.data() + (size_t)r * msg->row_step;
        for (uint32_t c = 0; c < msg->width; c++) {
            const uint8_t *pr = row + (size_t)c * msg->point_step;
            RawPoint p{*(const float *)(pr + fx->offset),
                       *(const float *)(pr + fy->offset),
                       *(const float *)(pr + fz->offset),
                       read_t(pr),
                       pc2_intensity(*msg, fi, pr)};
            if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(p.t)) {
                g_cnt_nonfinite_pts++;
                continue;
            }
            pts.push_back(p);
        }
    }
    if (pts.empty()) { cloud->clear(); return false; }

    // Auto-detect the t unit: pick the LARGEST scale in {1, 1e-3, 1e-6, 1e-9}
    // whose resulting scan span is <= 10 s (a real scan is 10 ms..1 s). This
    // resolves sec-unit clouds (span ~0.05 raw) vs ns-unit clouds (span ~1e8
    // raw) unambiguously and matches the finalize_scan span guard.
    if (ft) {
        double t_hi = 0.0;
        for (const auto &p : pts) t_hi = max(t_hi, fabs(p.t));
        double t_scale = 1.0;
        while (t_scale > 1e-9 && t_hi * t_scale > 10.0) t_scale *= 1e-3;
        if (t_scale != 1.0) {
            static double last_scale = 0.0;
            if (last_scale != t_scale) {
                printf("PointCloud2 t unit auto-detected: x%g (max |t| = %.6g)\n",
                       t_scale, t_hi);
                last_scale = t_scale;
            }
            for (auto &p : pts) p.t *= t_scale;
        }
    }

    precondition_scan(pts, cfg);
    vector<RawPoint> valid_pts = decimate_scan(pts, cfg);
    return finalize_scan(valid_pts, header_time, cfg, cloud, beg_t, end_t);
}

// Sequential LiDAR stream over one bag topic. Mirrors the .bin runner's
// LidarFileIndex semantics: skip_scans drops the first N messages,
// max_scans caps the message index at skip+max; invalid messages are
// skipped transparently (like unreadable .bin files).
class BagLidarStream {
public:
    bool open(rosbag::Bag &bag, const string &topic, int skip_scans, int max_scans) {
        topic_ = topic;
        skip_ = max(0, skip_scans);
        limit_ = (max_scans > 0) ? (long)skip_ + max_scans : -1;
        view_.reset(new rosbag::View(bag, rosbag::TopicQuery(topic)));
        it_ = view_->begin();
        end_it_ = view_->end();
        total_ = (long)view_->size();
        return total_ > 0;
    }

    long total() const { return total_; }

    // Advance to the next convertible scan; false once the stream is exhausted.
    bool next(PointCloudXYZI::Ptr &cloud, double &beg_t, double &end_t, const Config &cfg) {
        while (it_ != end_it_) {
            long idx = consumed_++;
            const rosbag::MessageInstance m = *it_++;
            if (idx < skip_) continue;
            if (limit_ >= 0 && idx >= limit_) break;

            bool ok = false;
            const string &dt = m.getDataType();
            if (dt == "livox_ros_driver/CustomMsg")
                ok = convert_custommsg(m, cfg, cloud, beg_t, end_t);
            else if (dt == "sensor_msgs/PointCloud2")
                ok = convert_pointcloud2(m, cfg, cloud, beg_t, end_t);
            else {
                static bool warned = false;
                if (!warned) {
                    fprintf(stderr, "WARN: unsupported LiDAR datatype '%s' on %s\n",
                            dt.c_str(), m.getTopic().c_str());
                    warned = true;
                }
            }
            if (ok) return true;
            // invalid/empty message → skip and retry (bad-file semantics)
        }
        return false;
    }

private:
    string topic_;
    unique_ptr<rosbag::View> view_;
    rosbag::View::iterator it_, end_it_;
    long total_ = 0, consumed_ = 0;
    int skip_ = 0;
    long limit_ = -1;
};

void print_usage(const char *prog) {
    printf("Usage: %s --bag_path <path.bag> [options]\n", prog);
    printf("  --config <path>       JSON config file (CLI args override JSON values)\n");
    printf("  --bag_path, --lidar_topic, --imu_topic, --output_dir\n");
    printf("  --max_scans, --skip_scans, --blind, --filter_num\n");
    printf("  --prior_type <wnoj|wnoa|const_acc>   motion prior for ablation\n");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    setlinebuf(stdout);
    Config cfg;

    // Phase 1: load JSON config if specified
    for (int i = 1; i < argc; i++) {
        if (string(argv[i]) == "--config" && i + 1 < argc) {
            load_config_json(cfg, argv[++i]);
            break;
        }
    }

    // Phase 2: CLI args override JSON values
    for (int i = 1; i < argc; i++) {
        string a(argv[i]);
        if (a == "--config" && i + 1 < argc) { ++i; }  // skip, already processed
        else if (a == "--bag_path" && i+1<argc) cfg.bag_path = argv[++i];
        else if (a == "--lidar_topic" && i+1<argc) cfg.lidar_topic = argv[++i];
        else if (a == "--imu_topic" && i+1<argc) cfg.imu_topic = argv[++i];
        else if (a == "--output_dir" && i+1<argc) { cfg.output_dir = argv[++i]; cfg.output_dir_from_cli = true; }
        else if (a == "--max_scans" && i+1<argc) cfg.max_scans = atoi(argv[++i]);
        else if (a == "--skip_scans" && i+1<argc) cfg.skip_scans = atoi(argv[++i]);
        else if (a == "--blind" && i+1<argc) cfg.blind = atof(argv[++i]);
        else if (a == "--lidar_max_iter" && i+1<argc) cfg.lidar_max_iter = atoi(argv[++i]);
        else if (a == "--filter_num" && i+1<argc) cfg.point_filter_num = atoi(argv[++i]);
        else if (a == "--prior_type" && i+1<argc) cfg.prior_type = argv[++i];
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    }

    if (cfg.bag_path.empty()) {
        fprintf(stderr, "ERROR: --bag_path is required.\n");
        if (cfg.is_bin_config)
            fprintf(stderr,
                    "NOTE: this JSON has no bag_path section (only lidar_dir/imu_path). "
                    "Add bag_path/lidar_topic/imu_topic (+ accel_input_unit, lidar_type, "
                    "imu_convention) to run this config directly on the raw bag, or use "
                    "a config that already carries them.\n");
        print_usage(argv[0]); return 1;
    }
    // Output: NEVER reuse the JSON's output_dir — that belongs to the .bin
    // runner in a shared config and overwriting its results would be silent
    // data loss. bag_output_dir wins, else derive from the bag location.
    // (--output_dir on the command line overrides both.)
    if (cfg.output_dir_from_cli) {
        // keep
    } else {
        cfg.output_dir = cfg.bag_output_dir.empty()
            ? boost::filesystem::path(cfg.bag_path).parent_path().string()
              + "/wnoj_ekf_lio_bag_result"
            : cfg.bag_output_dir;
    }

    boost::system::error_code output_error;
    boost::filesystem::create_directories(cfg.output_dir, output_error);
    if (output_error) {
        fprintf(stderr, "ERROR: cannot create output directory %s: %s\n",
                cfg.output_dir.c_str(), output_error.message().c_str());
        return 1;
    }

    printf("WNOJ-EKF LIO (bag runner)\n  Bag:   %s\n  Out:   %s\n",
           cfg.bag_path.c_str(), cfg.output_dir.c_str());

    // ---- Open bag, resolve topics ----
    rosbag::Bag bag;
    try {
        bag.open(cfg.bag_path, rosbag::bagmode::Read);
    } catch (rosbag::BagException &e) {
        fprintf(stderr, "ERROR: cannot open bag %s: %s\n", cfg.bag_path.c_str(), e.what());
        return 1;
    }

    BagTopics topics = probe_bag_topics(bag);
    if (cfg.lidar_topic.empty()) {
        // Prefer livox CustomMsg (per-point device times), else PointCloud2.
        if (!topics.custom.empty()) cfg.lidar_topic = topics.custom.front();
        else if (!topics.pc2.empty()) cfg.lidar_topic = topics.pc2.front();
        else {
            fprintf(stderr, "ERROR: no livox CustomMsg or PointCloud2 topic in bag; "
                            "set lidar_topic explicitly.\n");
            return 1;
        }
        if (topics.custom.size() > 1 || topics.pc2.size() > 1)
            fprintf(stderr, "NOTE: multiple LiDAR topics in bag, using '%s' "
                            "(set lidar_topic to override)\n", cfg.lidar_topic.c_str());
    }
    if (cfg.imu_enabled && cfg.imu_topic.empty()) {
        if (topics.imu.empty()) {
            fprintf(stderr, "ERROR: no sensor_msgs/Imu topic in bag; "
                            "set imu_topic explicitly or disable IMU.\n");
            return 1;
        }
        if (topics.imu.size() > 1) {
            // Ambiguous: bags often carry several IMUs (e.g. VIRAL has both
            // /dji_sdk/imu and /imu/imu with different frames/rates). Picking
            // one silently is a footgun — require an explicit choice.
            fprintf(stderr, "ERROR: multiple IMU topics in bag; set imu_topic explicitly. Candidates:\n");
            for (const auto &t : topics.imu) fprintf(stderr, "    %s\n", t.c_str());
            return 1;
        }
        cfg.imu_topic = topics.imu.front();
    }
    printf("  Lidar: %s (type=%s, %s convention)\n  IMU:   %s (convention=%s acc_unit=%s)\n",
           cfg.lidar_topic.c_str(), cfg.lidar_type.c_str(),
           lidar_type_is_flu(cfg) ? "identity FLU" : "URF->FLU (z,-y,x)",
           cfg.imu_enabled ? cfg.imu_topic.c_str() : "(disabled)",
           cfg.imu_convention.c_str(), cfg.accel_input_unit.c_str());

    // ---- Load data ----
    vector<ImuBinaryEntry> imu_entries;
    if (cfg.imu_enabled) imu_entries = load_imu_from_bag(bag, cfg.imu_topic, cfg);
    if (cfg.imu_enabled && imu_entries.empty()) return 1;

    BagLidarStream lidar_stream;
    if (!lidar_stream.open(bag, cfg.lidar_topic, cfg.skip_scans, cfg.max_scans)) {
        fprintf(stderr, "ERROR: no LiDAR messages on topic %s\n", cfg.lidar_topic.c_str());
        return 1;
    }
    printf("Found %ld lidar messages (lazy stream from bag)\n", lidar_stream.total());
    if (cfg.skip_scans > 0)
        printf("Skipped first %d scans\n", cfg.skip_scans);
    if (cfg.max_scans > 0)
        printf("Capped at %d scans after skip\n", cfg.max_scans);

    // ---- Init EKF ----
    g_state.P.setIdentity();
    g_state.P *= 1e-3;

    // Motion prior selection + process-noise assembly (ablation, reviewer R1.1)
    g_state.q_continuous = (cfg.q_semantics != "per_step_legacy");
    g_state.q_ref_dt     = cfg.q_ref_dt;
    printf("Q semantics: %s (ref_dt=%.4f)\n",
           g_state.q_continuous ? "continuous" : "per_step_legacy", g_state.q_ref_dt);
    if (cfg.prior_type == "wnoj") {
        g_state.prior_type = PriorType::WNOJ;
        g_state.Q.diagonal() << cfg.Q_xy_jerk, cfg.Q_xy_jerk, cfg.Q_z_jerk,
                                cfg.Q_ang_xy_jerk, cfg.Q_ang_xy_jerk, cfg.Q_ang_z_jerk;
        printf("Prior: WNOJ  Q_jerk=[%.4g %.4g %.4g %.4g]\n",
               cfg.Q_xy_jerk, cfg.Q_z_jerk, cfg.Q_ang_xy_jerk, cfg.Q_ang_z_jerk);
    } else if (cfg.prior_type == "wnoa") {
        g_state.prior_type = PriorType::WNOA;
        double q_xy  = cfg.Q_xy_acc    >= 0 ? cfg.Q_xy_acc    : cfg.Q_xy_jerk    * 1e-4;
        double q_z   = cfg.Q_z_acc     >= 0 ? cfg.Q_z_acc     : cfg.Q_z_jerk     * 1e-4;
        double q_axy = cfg.Q_ang_xy_acc >= 0 ? cfg.Q_ang_xy_acc : cfg.Q_ang_xy_jerk * 1e-4;
        double q_az  = cfg.Q_ang_z_acc  >= 0 ? cfg.Q_ang_z_acc  : cfg.Q_ang_z_jerk  * 1e-4;
        g_state.Q.diagonal() << q_xy, q_xy, q_z, q_axy, q_axy, q_az;
        printf("Prior: WNOA  Q_acc=[%.4g %.4g %.4g %.4g] (per-step variance)\n",
               q_xy, q_z, q_axy, q_az);
    } else if (cfg.prior_type == "const_acc") {
        g_state.prior_type = PriorType::CONST_ACC;
        g_state.q_floor_scale = cfg.q_floor_scale;
        g_state.Q.diagonal() << cfg.Q_xy_jerk, cfg.Q_xy_jerk, cfg.Q_z_jerk,
                                cfg.Q_ang_xy_jerk, cfg.Q_ang_xy_jerk, cfg.Q_ang_z_jerk;
        printf("Prior: CONST_ACC (floor scale %.2g)\n", cfg.q_floor_scale);
    } else {
        fprintf(stderr, "ERROR: unknown prior_type '%s' (expected wnoj|wnoa|const_acc)\n",
                cfg.prior_type.c_str());
        return 1;
    }

    g_imu_meas.set_noise(cfg.imu_acc_xy_var, cfg.imu_acc_z_var,
                         cfg.imu_gyro_xy_var, cfg.imu_gyro_z_var);
    g_imu_meas.gravity = V3D(0, 0, -G_m_s2);
    g_lidar_meas.R_noise = cfg.lidar_R_noise;

    // ---- Init augmented state (sensor-driven) ----
    // Gravity init: search for the first STATIONARY window (gyro + accel
    // magnitude consistency), like FAST-LIO/Point-LIO. Falls back to the
    // first 50 samples when no stationary window is found.
    // (imu_entries already hold FLU values — the convention flip happened at
    // load time; numerically identical to the .bin runner for "frd".)
    V3D mean_acc = V3D::Zero();
    if (cfg.imu_enabled) {
        int n_total = (int)imu_entries.size();
        int search_end = min(n_total, 20000);          // search first ~100-200 s
        int win = min(100, n_total);                    // 0.5-1 s window
        const double G_REF = 9.81, G_TOL = 0.15, GYR_TOL = 0.02;
        int best_start = 0; bool found = false;
        for (int s = 0; s + win <= search_end; s += 10) {
            V3D acc_sum = V3D::Zero(); V3D gyr_sum = V3D::Zero();
            double gmin = 1e9, gmax = -1e9;
            for (int i = s; i < s + win; i++) {
                V3D a(imu_entries[i].acc_x, imu_entries[i].acc_y, imu_entries[i].acc_z);
                V3D w(imu_entries[i].ang_vel_x, imu_entries[i].ang_vel_y, imu_entries[i].ang_vel_z);
                acc_sum += a; gyr_sum += w;
                double g = a.norm();
                gmin = min(gmin, g); gmax = max(gmax, g);
            }
            V3D am = acc_sum / win, wm = gyr_sum / win;
            if (fabs(am.norm() - G_REF) < G_TOL && wm.norm() < GYR_TOL) {
                best_start = s; found = true; break;
            }
        }
        int n_init = found ? win : min(50, n_total);
        int i0 = found ? best_start : 0;
        for (int i = i0; i < i0 + n_init; i++)
            mean_acc += V3D(imu_entries[i].acc_x, imu_entries[i].acc_y, imu_entries[i].acc_z);
        mean_acc /= n_init;
        printf("Gravity init: %s window at IMU sample %d (%d samples, "
               "|mean_acc|=%.3f m/s^2)\n",
               found ? "STATIONARY" : "fallback(first-50)",
               i0, n_init, mean_acc.norm());
    }
    // Build initial extrinsic rotation matrix from config
    M3D R_LI_init = M3D::Identity();
    if (cfg.imu_ext_R.size() >= 9) {
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                R_LI_init(r, c) = cfg.imu_ext_R[r * 3 + c];
    }
    V3D p_LI_init(cfg.imu_ext_p.size() >= 3 ? cfg.imu_ext_p[0] : 0,
                  cfg.imu_ext_p.size() >= 3 ? cfg.imu_ext_p[1] : 0,
                  cfg.imu_ext_p.size() >= 3 ? cfg.imu_ext_p[2] : 0);

    g_aug_state.init(cfg.imu_enabled, cfg.grav_init_cov, mean_acc, g_imu_meas,
                     cfg.ext_est, cfg.imu_ext_R_cov, cfg.imu_ext_p_cov,
                     R_LI_init, p_LI_init,
                     cfg.bias_est, cfg.Q_ba, cfg.Q_bg,
                     cfg.bias_ba_cov, cfg.bias_bg_cov);

    // Fixed-extrinsic (lever-arm) mode: compensation without state
    // augmentation; requires IMU updates enabled and ext estimation disabled.
    g_aug_state.ext_fixed_en = cfg.ext_fixed_en && cfg.imu_enabled && !cfg.ext_est;
    if (g_aug_state.ext_fixed_en) {
        g_aug_state.ext_R_fixed = R_LI_init;
        g_aug_state.ext_p_fixed = p_LI_init;
        printf("Fixed extrinsic (lever-arm compensation only): "
               "p_LI=(%.4f,%.4f,%.4f)\n",
               p_LI_init(0), p_LI_init(1), p_LI_init(2));
    }

    g_ikdtree.set_downsample_param(cfg.filter_size_map);
    g_downsize_surf.setLeafSize(cfg.filter_size_surf, cfg.filter_size_surf, cfg.filter_size_surf);
    g_downsize_map.setLeafSize(cfg.filter_size_map, cfg.filter_size_map, cfg.filter_size_map);

    // ---- Output files ----
    string odom_path = cfg.output_dir + "/odometry.csv";
    ofstream odom(odom_path);
    odom << "timestamp,x,y,z,qx,qy,qz,qw" << endl;
    odom << fixed << setprecision(9);

    string state_path = cfg.output_dir + "/state_log.csv";
    ofstream slog(state_path);
    g_aug_state.write_log_header(slog);
    slog << fixed << setprecision(9);

    string pred_path = cfg.output_dir + "/prediction_log.csv";
    ofstream plog(pred_path);
    plog << "timestamp,p_x,p_y,p_z,v_x,v_y,v_z,a_x,a_y,a_z,"
         << "roll,pitch,yaw,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z" << endl;
    plog << fixed << setprecision(9);

    string time_path = cfg.output_dir + "/time_log.csv";
    ofstream tlog(time_path);
    tlog << "time_stamp,total_time,imu_update_time,imu_predict_time,n_imu_updates,"
         << "dewarp_time,downsample_time,lidar_update_time,map_incremental_time,"
         << "read_lidar_time,"
         << "scan_point_size,tree_size_st,tree_size_end,add_point_size" << endl;
    tlog << fixed << setprecision(9);

    auto log_predict = [&](double t) {
        V3D euler = RotMtoEuler(g_state.R);
        plog << t
             << "," << g_state.p(0) << "," << g_state.p(1) << "," << g_state.p(2)
             << "," << g_state.v(0) << "," << g_state.v(1) << "," << g_state.v(2)
             << "," << g_state.a(0) << "," << g_state.a(1) << "," << g_state.a(2)
             << "," << euler(0) << "," << euler(1) << "," << euler(2)
             << "," << g_state.omega(0) << "," << g_state.omega(1) << "," << g_state.omega(2)
             << "," << g_state.alpha(0) << "," << g_state.alpha(1) << "," << g_state.alpha(2)
             << endl;
    };

    PointCloudXYZI::Ptr pcl_save(new PointCloudXYZI());

    // ---- Main loop ----
    signal(SIGINT, sig_handler);
    size_t scan_idx = 0, imu_idx = 0;
    bool first_scan = true;

    // State history for dewarping
    vector<WNOJState> state_hist;
    vector<double> state_times;

    // Preload first lidar scan
    PointCloudXYZI::Ptr next_cloud(new PointCloudXYZI());
    double lidar_begin = 0, lidar_end = 0;
    bool has_next_scan = false;
    has_next_scan = lidar_stream.next(next_cloud, lidar_begin, lidar_end, cfg);

    // Skip to first IMU entry that's before first lidar scan (if possible)
    if (has_next_scan) {
        while (imu_idx < imu_entries.size() &&
               imu_entries[imu_idx].ts_ns * 1e-9 < lidar_end)
            imu_idx++;
        if (imu_idx > 0)
            imu_idx--;  // start just before lidar
    }


    // Helper: one IMU EKF update step
    auto imu_update_step = [&](int idx) {
        auto t0 = chrono::steady_clock::now();
        // imu_entries already hold FLU values (convention flip at load time).
        V3D z_acc(imu_entries[idx].acc_x, imu_entries[idx].acc_y, imu_entries[idx].acc_z);
        V3D z_gyro(imu_entries[idx].ang_vel_x, imu_entries[idx].ang_vel_y, imu_entries[idx].ang_vel_z);
        g_aug_state.imu_update(g_imu_meas, z_acc, z_gyro);
        auto t1 = chrono::steady_clock::now();
        g_t_imu_acc += chrono::duration<double>(t1 - t0).count();
        g_n_imu_updates++;
    };

    // LiDAR processing helper (called when state is at lidar_end_time)
    auto process_lidar = [&]() {
        // NOTE: g_t_lidar_begin_wall is set OUTSIDE (after pre-read) to match
        // FAST-LIO's t0-after-file-read accounting.

        // ---- Dewarp ----
        auto t_dew0 = chrono::steady_clock::now();
        PointCloudXYZI::Ptr dewarped;
        if (first_scan || !cfg.dewarp_en) {
            dewarped = next_cloud;
        } else {
            dewarped = dewarp_scan(next_cloud, lidar_end, state_hist, state_times, g_state);
        }
        g_t_dewarp = chrono::duration<double>(chrono::steady_clock::now() - t_dew0).count();

        if (first_scan) {
            g_first_lidar_time = lidar_begin;
            first_scan = false;
            // Build initial ikd-tree from raw cloud
            g_downsize_surf.setInputCloud(dewarped);
            g_downsize_surf.filter(*g_feats_down_body);
            int sz = g_feats_down_body->points.size();
            if (sz > 5) {
                g_feats_down_world->resize(sz);
                for (int i = 0; i < sz; i++) {
                    V3D pb(g_feats_down_body->points[i].x, g_feats_down_body->points[i].y, g_feats_down_body->points[i].z);
                    V3D pw = g_state.R * pb + g_state.p;
                    g_feats_down_world->points[i].x = pw(0);
                    g_feats_down_world->points[i].y = pw(1);
                    g_feats_down_world->points[i].z = pw(2);
                }
                g_ikdtree.Build(g_feats_down_world->points);
            }
        } else {
            // ---- Downsample ----
            auto t_ds0 = chrono::steady_clock::now();
            g_downsize_surf.setInputCloud(dewarped);
            g_downsize_surf.filter(*g_feats_down_body);
            g_t_downsample = chrono::duration<double>(chrono::steady_clock::now() - t_ds0).count();

            int feats_sz = g_feats_down_body->points.size();
            PointCloudXYZI &cloud_for_lidar = *g_feats_down_body;

            int M = 0;
            vector<PointVector> nearest_points;
            int tree_size_st = g_ikdtree.size();

            // ---- LiDAR EKF update ----
            auto t_lu0 = chrono::steady_clock::now();
            M = g_aug_state.lidar_update(g_lidar_meas, cloud_for_lidar,
                                         g_ikdtree, cfg.lidar_max_iter, g_lidar_meas.R_noise,
                                         nearest_points);
            g_t_lidar_update = chrono::duration<double>(chrono::steady_clock::now() - t_lu0).count();

            fprintf(stderr, "  lidar %zu->%d pts, tree=%d... %d ok\n", dewarped->size(), feats_sz, g_ikdtree.size(), M);

            // ---- Map incremental ----
            g_add_point_size = 0;
            auto t_map0 = chrono::steady_clock::now();
            if (feats_sz >= 5 && g_ikdtree.Root_Node != nullptr) {
                V3D pos_lid = g_state.p;
                lasermap_fov_segment(pos_lid, cfg.cube_len, cfg.det_range);
                map_incremental(nearest_points, feats_sz, true, cfg.filter_size_map);
                for (int i = 0; i < feats_sz; i++) {
                    PointType po;
                    V3D pb(g_feats_down_body->points[i].x, g_feats_down_body->points[i].y, g_feats_down_body->points[i].z);
                    V3D pw = g_state.R * pb + g_state.p;
                    po.x = pw(0); po.y = pw(1); po.z = pw(2);
                    po.intensity = g_feats_down_body->points[i].intensity;
                    if (cfg.pcd_save_en) pcl_save->push_back(po);
                }
                g_add_point_size = feats_sz;
            }
            g_t_map_incremental = chrono::duration<double>(chrono::steady_clock::now() - t_map0).count();

            int tree_size_end = g_ikdtree.size();

            // ---- Odometry & state log ----
            Eigen::Quaterniond q(g_state.R);
            odom << lidar_end << "," << g_state.p(0) << "," << g_state.p(1) << "," << g_state.p(2) << ","
                 << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << endl;

            g_aug_state.write_log_state(slog, lidar_end);
            printf("[%zu] t=%.3f pos=(%.2f %.2f %.2f) map=%d pts lidar_res=%d\n",
                   scan_idx, lidar_end - g_first_lidar_time,
                   g_state.p(0), g_state.p(1), g_state.p(2), g_ikdtree.size(), M);
            fflush(stdout);

            // ---- Write time_log row ----
            // total_time = pure processing (t5 - t0), excludes file I/O.
            // t0 = g_t_lidar_begin_wall (set in main loop AFTER pre-read).
            double t_now = chrono::duration<double>(
                chrono::steady_clock::now().time_since_epoch()).count();
            double total_time = t_now - g_t_lidar_begin_wall;
            tlog << lidar_end << "," << total_time << ","
                 << g_t_imu_acc << "," << g_t_predict_acc << "," << g_n_imu_updates << ","
                 << g_t_dewarp << "," << g_t_downsample << "," << g_t_lidar_update << ","
                 << g_t_map_incremental << ","
                 << g_t_read_lidar << ","
                 << feats_sz << "," << tree_size_st << "," << tree_size_end << ","
                 << g_add_point_size << endl;

            // Reset per-LiDAR-interval accumulators
            g_t_imu_acc = 0.0; g_t_predict_acc = 0.0; g_n_imu_updates = 0;
            g_t_dewarp = 0.0; g_t_downsample = 0.0; g_t_lidar_update = 0.0;
            g_t_map_incremental = 0.0; g_t_read_lidar = 0.0; g_add_point_size = 0;
        }
    };

    // ---- Main loop: strict chronological event processing (v1.1) ----
    // Events (IMU samples and LiDAR scan-ends) are consumed in timestamp
    // order, one event per iteration:
    //   IMU event  j: predict(t_j) then update with sample j (no off-by-one)
    //   LiDAR event: predict(scan end) then process the scan
    // The filter clock therefore never moves backwards, no event is starved,
    // and loop_rate no longer influences estimation in any way (it is kept in
    // the config schema for compatibility only).
    if (cfg.imu_enabled) g_state.last_time = imu_entries.front().ts_ns * 1e-9;

    while (!g_flg_exit) {
        // Load next scan if needed (bad message → skipped inside the stream;
        // no virtual clock is involved, so skipping cannot corrupt timing).
        if (!has_next_scan) {
            has_next_scan = lidar_stream.next(next_cloud, lidar_begin, lidar_end, cfg);
            if (!has_next_scan) break;   // all scans exhausted → done
        }

        double imu_t   = (cfg.imu_enabled && imu_idx + 1 < imu_entries.size())
                         ? imu_entries[imu_idx + 1].ts_ns * 1e-9 : INFINITY;
        double lidar_t = lidar_end;

        if (lidar_t <= imu_t) {
            // Record wall-clock at start of LiDAR processing (AFTER bag read,
            // matching FAST-LIO's t0-after-readLidarBin accounting).
            g_t_lidar_begin_wall = chrono::duration<double>(
                chrono::steady_clock::now().time_since_epoch()).count();

            // LiDAR scan end time reached: predict to scan end, process
            if (!first_scan) {
                auto t_p0 = chrono::steady_clock::now();
                g_aug_state.predict(lidar_t);
                g_t_predict_acc += chrono::duration<double>(chrono::steady_clock::now() - t_p0).count();
                log_predict(lidar_t);
                // Bracket the scan with the predicted endpoint, including in LiDAR-only mode.
                if (g_state.last_time > state_times.back()) {
                    state_hist.push_back(g_state);
                    state_times.push_back(g_state.last_time);
                }
            } else {
                g_state.last_time = lidar_t;  // first scan: align clock
            }
            process_lidar();
            state_hist.clear(); state_times.clear();
            state_hist.push_back(g_state);
            state_times.push_back(g_state.last_time);
            scan_idx++;
            has_next_scan = false;

            // Pre-read next lidar message (I/O overhead, timed separately)
            g_t_read_lidar = 0.0;
            auto t_io0 = chrono::steady_clock::now();
            has_next_scan = lidar_stream.next(next_cloud, lidar_begin, lidar_end, cfg);
            g_t_read_lidar = chrono::duration<double>(chrono::steady_clock::now() - t_io0).count();
        } else {
            // IMU sample j = imu_idx+1 is due: predict to ITS OWN timestamp,
            // then update with the SAME sample (v1.0 predicted to t_{j} but
            // updated with sample j-1 — a 1-sample misalignment).
            size_t j = imu_idx + 1;
            if (!first_scan) {
                auto t_p0 = chrono::steady_clock::now();
                g_aug_state.predict(imu_t);
                g_t_predict_acc += chrono::duration<double>(chrono::steady_clock::now() - t_p0).count();
                log_predict(imu_t);
                imu_update_step((int)j);
                state_hist.push_back(g_state);
                state_times.push_back(g_state.last_time);
            }
            imu_idx++;
        }
    }

    // ---- Save final map ----
    if (cfg.pcd_save_en && pcl_save->size() > 0) {
        string pcd = cfg.output_dir + "/full_map.pcd";
        pcl::PCDWriter w; w.writeBinary(pcd, *pcl_save);
        printf("Saved map: %zu pts -> %s\n", pcl_save->size(), pcd.c_str());
    }
    odom.close();
    slog.close();
    plog.close();
    tlog.close();
    bag.close();
    printf("Done. %zu scans processed.\n", scan_idx);
    // Time-handling diagnostics (v1.1): all counters must be 0 on healthy
    // datasets; nonzero values indicate source-data anomalies (non-monotonic
    // IMU stream, frames overlapping the pose-history window).
    printf("Diagnostics: backward_dt=%ld dt_gap=%ld pt_time_regression=%ld "
           "dewarp_extrap=%ld nonfinite_pts=%ld\n",
           g_aug_state.cnt_backward_dt, g_aug_state.cnt_dt_gap,
           g_cnt_pt_time_regression, g_cnt_dewarp_extrap, g_cnt_nonfinite_pts);
    return 0;
}
