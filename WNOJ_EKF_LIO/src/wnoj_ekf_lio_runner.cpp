// WNOJ-EKF LiDAR-Inertial Odometry
// Offline runner: reads lidar .bin + IMU binary, runs WNOJ-EKF pipeline.
//
// Coordinate conventions (both converted to FLU at load, configurable):
//   IMU   imu_convention "frd" (default, legacy racing bins): FRD -> FLU via (x,-y,-z)
//                    "flu" (TIERS/VIRAL raw extractions): identity
//         accel_input_unit "ms2" (default) | "g"  — accelerometer unit in the
//         bin; "g" is scaled by G_m_s2 in place right after loading.
//   Lidar lidar_type "racing" (default): URF -> FLU via (z, -y, x)
//              "livox"/"ouster": already FLU (identity)
//         point_fields (optional config): per-field {offset, dtype} layout of
//         one point_step record in raw-extraction bins (x/y/z/t/intensity);
//         absent = legacy 5xfloat32 layout (x@0,y@4,z@8,t@12,int@16).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <dirent.h>
#include <sys/stat.h>
#include <csignal>
#include <boost/filesystem.hpp>
#include <boost/make_shared.hpp>

#include <Eigen/Dense>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>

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

#pragma pack(push, 1)
struct ImuBinaryEntry {
    int64_t ts_ns;
    double  ang_vel_x, ang_vel_y, ang_vel_z;
    double  acc_x, acc_y, acc_z;
};
#pragma pack(pop)

// Per-point field of a raw-extraction bin: byte offset within one point_step
// record + datatype. Defaults reproduce the legacy 5xfloat32 layout.
enum PtDType : uint8_t { DT_NONE, DT_I1, DT_U1, DT_I2, DT_U2, DT_I4, DT_U4, DT_I8, DT_U8, DT_F4, DT_F8 };
struct PtField {
    int    offset = -1;
    PtDType dtype = DT_NONE;
};
static PtDType parse_pt_dtype(const string &s) {
    if (s == "i1") return DT_I1;  if (s == "u1") return DT_U1;
    if (s == "i2") return DT_I2;  if (s == "u2") return DT_U2;
    if (s == "i4") return DT_I4;  if (s == "u4") return DT_U4;
    if (s == "i8") return DT_I8;  if (s == "u8") return DT_U8;
    if (s == "f4") return DT_F4;  if (s == "f8") return DT_F8;
    return DT_NONE;
}
static int pt_dtype_size(PtDType dt) {
    switch (dt) {
        case DT_I1: case DT_U1: return 1;
        case DT_I2: case DT_U2: return 2;
        case DT_I4: case DT_U4: case DT_F4: return 4;
        case DT_I8: case DT_U8: case DT_F8: return 8;
        default: return 0;
    }
}
static double read_pt_scalar(const uint8_t *p, PtDType dt) {
    switch (dt) {
        case DT_I1: return *(const int8_t  *)p;
        case DT_U1: return (double)(*p);
        case DT_I2: return *(const int16_t *)p;
        case DT_U2: return *(const uint16_t *)p;
        case DT_I4: return *(const int32_t *)p;
        case DT_U4: return (double)*(const uint32_t *)p;
        case DT_I8: return (double)*(const int64_t *)p;
        case DT_U8: return (double)*(const uint64_t *)p;
        case DT_F4: return *(const float  *)p;
        case DT_F8: return *(const double *)p;
        default: return 0.0;
    }
}


struct Config {
    string lidar_dir, imu_path, output_dir;
    // Lidar type / frame convention of the points being read (unified
    // semantics with the bag runner; converters store the NATIVE frame):
    //   "racing" (default) = URF layout, FLU = (z,-y,x). The racing .bin
    //                       (verbatim driver output) and any .bin produced
    //                       by the OLD rotating converters are this layout.
    //   "livox"  = standard Livox frame (x fwd, y left, z up) = FLU, identity
    //   "ouster" = Ouster OS frame (x fwd, y left, z up) = FLU, identity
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
    // Per-sensor/dataset LiDAR bin time interface (sub-object "lidar_time").
    // Bin convention: per-point t is an offset FROM the header timestamp
    // (header sec/nsec), in unit lt_t_unit. The header itself sits at
    //   "mid"   scan midpoint (racing Livox, avia, VIRAL converters) — t spans ±span/2
    //   "start" scan start                                   — t spans [0, span]
    //   "end"   scan end                                     — t spans [-span, 0]
    // Point offsets are relative to the header unless they explicitly use scan start.
    string lt_header_ref  = "mid";
    string lt_t_unit      = "sec";   // sec | ms | us | ns
    bool   lt_offsets_from_scan_start = false;  // scan-end header with unsigned offsets
    bool   lt_sort_by_time = true;   // sort points by t (Ouster order is non-monotonic)
    // Raw-bin conventions (see file header); defaults = legacy racing bins.
    double imu_time_offset_s = 0.0;  // Add to IMU stamps in the LiDAR/ROS clock.
    string imu_convention   = "frd";  // "frd": (x,-y,-z) | "flu": identity
    string accel_input_unit = "ms2";  // "ms2" | "g" (accelerometer unit in the bin)
    PtField pf_x{0, DT_F4}, pf_y{4, DT_F4}, pf_z{8, DT_F4},
            pf_t{12, DT_F4}, pf_i{16, DT_F4};  // legacy 5xfloat32 point layout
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
    LOAD_JSON_FIELD(cfg, j, lidar_dir);
    LOAD_JSON_FIELD(cfg, j, imu_path);
    LOAD_JSON_FIELD(cfg, j, output_dir);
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
        LOAD_JSON_FIELD(cfg, lt, lt_header_ref);
        LOAD_JSON_FIELD(cfg, lt, lt_t_unit);
        LOAD_JSON_FIELD(cfg, lt, lt_sort_by_time);
        LOAD_JSON_FIELD(cfg, lt, lt_offsets_from_scan_start);
    }
    LOAD_JSON_FIELD(cfg, j, imu_convention);
    LOAD_JSON_FIELD(cfg, j, imu_time_offset_s);
    LOAD_JSON_FIELD(cfg, j, accel_input_unit);
    if (j.contains("point_fields")) {
        const json &pf = j["point_fields"];
        auto load_field = [&](const char *name, PtField &out, bool required) -> bool {
            if (!pf.contains(name)) {
                if (required) return false;
                out = PtField{-1, DT_NONE};   // optional field absent from the bin
                return true;
            }
            const json &fjs = pf[name];
            if (!fjs.contains("offset") || !fjs.contains("dtype")) return false;
            out.offset = fjs["offset"].get<int>();
            out.dtype  = parse_pt_dtype(fjs["dtype"].get<string>());
            return out.offset >= 0 && out.dtype != DT_NONE;
        };
        if (load_field("x", cfg.pf_x, true) && load_field("y", cfg.pf_y, true) &&
            load_field("z", cfg.pf_z, true) && load_field("t", cfg.pf_t, false) &&
            load_field("intensity", cfg.pf_i, false)) {
            printf("Point fields: x@%d y@%d z@%d t@%d i@%d (t/i dtype %d/%d)\n",
                   cfg.pf_x.offset, cfg.pf_y.offset, cfg.pf_z.offset,
                   cfg.pf_t.offset, cfg.pf_i.offset, (int)cfg.pf_t.dtype, (int)cfg.pf_i.dtype);
        } else {
            fprintf(stderr, "ERROR: invalid 'point_fields' in config "
                            "(x/y/z required, each {offset:int, dtype:string})\n");
            exit(1);
        }
    }
    printf("Loaded config from %s\n", path.c_str());
    printf("Lidar time interface: header_ref=%s t_unit=%s sort=%d\n",
           cfg.lt_header_ref.c_str(), cfg.lt_t_unit.c_str(), (int)cfg.lt_sort_by_time);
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
double g_t_read_lidar      = 0.0;  // file read time (I/O)
int    g_add_point_size    = 0;

// Time-handling diagnostics (printed once at exit; all should stay 0 after
// the v1.1 chronological-loop/time fixes — see HANDOVER1-R1 findings).
long g_cnt_pt_time_regression = 0;  // intra-frame point-time decreases before sorting
long g_cnt_dewarp_extrap      = 0;  // dewarp lookups clamped to history bounds
long g_cnt_nonfinite_pts      = 0;  // non-finite points skipped at load (raw bins)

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
// Data loading — IMU: full load (7MB); Lidar: filename index only, lazy read
// ---------------------------------------------------------------------------

vector<ImuBinaryEntry> load_imu_binary(const string &path) {
    vector<ImuBinaryEntry> entries;
    ifstream f(path, ios::binary | ios::ate);
    if (!f) { fprintf(stderr, "ERROR: Cannot open %s\n", path.c_str()); return entries; }
    size_t sz = f.tellg(); f.seekg(0);
    entries.resize(sz / sizeof(ImuBinaryEntry));
    f.read((char*)entries.data(), sz);
    printf("Loaded %zu IMU entries from %s\n", entries.size(), path.c_str());
    return entries;
}

// Lazy lidar file index: scandir sorts by name (=timestamp), store paths only.
// Point cloud data is loaded one frame at a time via read_lidar_bin().
struct LidarFileIndex {
    string dir;
    vector<string> names;
    size_t size() const { return names.size(); }
    string path(size_t i) const { return dir + "/" + names[i]; }
    void resize(size_t n) { names.resize(n); }
    void erase_first(size_t n) { if (n < names.size()) names.erase(names.begin(), names.begin() + n); }
};

LidarFileIndex scan_lidar_dir(const string &dir) {
    LidarFileIndex idx;
    idx.dir = dir;
    struct dirent **namelist = nullptr;
    int n = scandir(dir.c_str(), &namelist, nullptr, alphasort);
    if (n < 0) { fprintf(stderr, "ERROR: Cannot open %s\n", dir.c_str()); return idx; }
    for (int i = 0; i < n; i++) {
        string nm(namelist[i]->d_name);
        if (nm.size() > 4 && nm.substr(nm.size()-4) == ".bin")
            idx.names.push_back(nm);
        free(namelist[i]);
    }
    free(namelist);
    return idx;
}

// Lidar-type frame convention: true when the points as read are already in
// FLU (identity mapping); false for the racing/URF layout (FLU = (z, -y, x)).
inline bool lidar_type_is_flu(const Config &cfg) {
    return cfg.lidar_type == "livox" || cfg.lidar_type == "ouster" ||
           cfg.lidar_type == "flu"   || cfg.lidar_type == "identity";
}

bool read_lidar_bin(const string &path, PointCloudXYZI::Ptr &cloud,
                    double &beg_t, double &end_t, const Config &cfg)
{
    ifstream f(path, ios::binary);
    if (!f) return false;

    uint32_t num_points;
    int64_t  frame_timestamp_ns;
    uint32_t point_step;
    int64_t  sec, nsec;
    uint16_t frame_id_len;

    f.read((char*)&num_points, 4);
    f.read((char*)&frame_timestamp_ns, 8);
    f.read((char*)&point_step, 4);
    f.read((char*)&sec, 8);
    f.read((char*)&nsec, 8);
    f.read((char*)&frame_id_len, 2);
    f.seekg(frame_id_len, ios::cur);

    if (!f || num_points == 0) return false;

    // Per-point time unit scaling (config "lidar_time".t_unit) → seconds.
    double t_scale = cfg.lt_t_unit == "sec" ? 1.0 :
                     cfg.lt_t_unit == "ms"  ? 1e-3 :
                     cfg.lt_t_unit == "us"  ? 1e-6 : 1e-9;

    // Validate the configured point layout against this file's point_step.
    auto fits = [&](const PtField &fl) {
        return fl.dtype == DT_NONE ||
               (fl.offset >= 0 && fl.offset + pt_dtype_size(fl.dtype) <= (int)point_step);
    };
    if (!fits(cfg.pf_x) || !fits(cfg.pf_y) || !fits(cfg.pf_z) ||
        !fits(cfg.pf_t) || !fits(cfg.pf_i)) {
        fprintf(stderr, "ERROR: point_fields layout does not fit point_step=%u in %s\n",
                point_step, path.c_str());
        return false;
    }

    vector<char> pt_buf(point_step);
    double min_t = numeric_limits<double>::max();
    double max_t = numeric_limits<double>::lowest();
    double last_point_offset = numeric_limits<double>::lowest();

    struct RawPoint { float x, y, z; double t; float intensity; };
    vector<RawPoint> valid_pts;
    valid_pts.reserve(num_points / cfg.point_filter_num);

    int kept = 0;
    double blind_sq = cfg.blind * cfg.blind;

    for (uint32_t i = 0; i < num_points; i++) {
        f.read(pt_buf.data(), point_step);
        const uint8_t *rec = (const uint8_t *)pt_buf.data();
        double px = read_pt_scalar(rec + cfg.pf_x.offset, cfg.pf_x.dtype);
        double py = read_pt_scalar(rec + cfg.pf_y.offset, cfg.pf_y.dtype);
        double pz = read_pt_scalar(rec + cfg.pf_z.offset, cfg.pf_z.dtype);
        double pi = cfg.pf_i.dtype == DT_NONE ? 0.0
                    : read_pt_scalar(rec + cfg.pf_i.offset, cfg.pf_i.dtype);
        double t_s = cfg.pf_t.dtype == DT_NONE ? 0.0
                     : read_pt_scalar(rec + cfg.pf_t.offset, cfg.pf_t.dtype) * t_scale;

        if (cfg.lt_offsets_from_scan_start && isfinite(t_s)) {
            last_point_offset = max(last_point_offset, t_s);
        }
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(t_s)) {
            g_cnt_nonfinite_pts++;
            continue;
        }
        if (px*px + py*py + pz*pz < blind_sq) continue;
        if (kept % cfg.point_filter_num != 0) { kept++; continue; }
        kept++;

        valid_pts.push_back({(float)px, (float)py, (float)pz, t_s, (float)pi});
        if (t_s < min_t) min_t = t_s;
        if (t_s > max_t) max_t = t_s;
    }

    if (valid_pts.empty()) {
        cloud->clear();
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

    // Anchor unsigned scan offsets to the raw last point before subsampling.
    const double header_time = sec + nsec * 1e-9;
    const double offset_origin = cfg.lt_offsets_from_scan_start
                                 ? header_time - last_point_offset : header_time;
    beg_t = offset_origin + min_t;
    end_t = offset_origin + max_t;

    // One-shot sanity check of the header_ref convention against the observed
    // frame shape (catches misconfigured datasets before they pollute deskew).
    {
        static bool warned = false;
        if (!warned) {
            double span = max_t - min_t;
            bool ok = true;
            if (cfg.lt_offsets_from_scan_start || cfg.lt_header_ref == "start")
                ok = fabs(min_t) < 0.2 * span;
            else if (cfg.lt_header_ref == "end") ok = fabs(max_t) < 0.2 * span;
            else ok = fabs(min_t + max_t) < 0.2 * span;  // "mid"
            if (!ok) {
                fprintf(stderr,
                        "WARN: lidar_time.header_ref='%s' inconsistent with frame "
                        "shape (t in [%.4f, %.4f] s) — check converter/config\n",
                        cfg.lt_header_ref.c_str(), min_t, max_t);
                warned = true;
            }
        }
    }

    // Build point cloud; curvature = point time in ms RELATIVE TO SCAN END
    // (≤ 0). dewarp_scan reconstructs each point time from the scan end.
    // racing/URF (Up/Right/Forward) -> FLU: FLU = (URF_z, -URF_y, URF_x);
    // livox/ouster raw dumps are already FLU (identity).
    const bool is_flu = lidar_type_is_flu(cfg);
    cloud->resize(valid_pts.size());
    for (size_t i = 0; i < valid_pts.size(); i++) {
        auto &pt = cloud->points[i];
        if (is_flu) {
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

void print_usage(const char *prog) {
    printf("Usage: %s --lidar_dir <path> [--imu_path <path>] [options]\n", prog);
    printf("  --config <path>       JSON config file (CLI args override JSON values)\n");
    printf("  --lidar_dir, --imu_path, --output_dir, --max_scans, --skip_scans\n");
    printf("  --blind, --filter_num\n");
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
        else if (a == "--lidar_dir" && i+1<argc) cfg.lidar_dir = argv[++i];
        else if (a == "--imu_path" && i+1<argc) cfg.imu_path = argv[++i];
        else if (a == "--output_dir" && i+1<argc) cfg.output_dir = argv[++i];
        else if (a == "--max_scans" && i+1<argc) cfg.max_scans = atoi(argv[++i]);
        else if (a == "--skip_scans" && i+1<argc) cfg.skip_scans = atoi(argv[++i]);
        else if (a == "--blind" && i+1<argc) cfg.blind = atof(argv[++i]);
        else if (a == "--lidar_max_iter" && i+1<argc) cfg.lidar_max_iter = atoi(argv[++i]);
        else if (a == "--filter_num" && i+1<argc) cfg.point_filter_num = atoi(argv[++i]);
        else if (a == "--prior_type" && i+1<argc) cfg.prior_type = argv[++i];
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    }

    if (cfg.lidar_dir.empty() || (cfg.imu_enabled && cfg.imu_path.empty())) {
        fprintf(stderr, "ERROR: --lidar_dir is required; --imu_path is required when IMU is enabled.\n");
        print_usage(argv[0]); return 1;
    }
    if (cfg.lt_offsets_from_scan_start && (cfg.lt_header_ref != "end" || cfg.pf_t.dtype == DT_NONE)) {
        fprintf(stderr, "ERROR: lt_offsets_from_scan_start requires lt_header_ref=end and point times.\n");
        return 1;
    }
    if (!isfinite(cfg.imu_time_offset_s)) {
        fprintf(stderr, "ERROR: imu_time_offset_s must be finite.\n");
        return 1;
    }
    if (cfg.lt_offsets_from_scan_start || cfg.imu_time_offset_s != 0.0) {
        printf("Time calibration: offsets_from_scan_start=%d imu_time_offset_s=%.6f\n",
               (int)cfg.lt_offsets_from_scan_start, cfg.imu_time_offset_s);
    }
    if (cfg.output_dir.empty()) cfg.output_dir = cfg.lidar_dir + "/../wnoj_ekf_lio_result";

    boost::system::error_code output_error;
    boost::filesystem::create_directories(cfg.output_dir, output_error);
    if (output_error) {
        fprintf(stderr, "ERROR: cannot create output directory %s: %s\n",
                cfg.output_dir.c_str(), output_error.message().c_str());
        return 1;
    }

    printf("WNOJ-EKF LIO\n  Lidar: %s (type=%s, %s convention)\n  IMU:   %s\n  Out:   %s\n",
           cfg.lidar_dir.c_str(), cfg.lidar_type.c_str(),
           lidar_type_is_flu(cfg) ? "identity FLU" : "URF->FLU (z,-y,x)",
           cfg.imu_path.c_str(), cfg.output_dir.c_str());

    // ---- Load data ----
    vector<ImuBinaryEntry> imu_entries;
    if (cfg.imu_enabled) imu_entries = load_imu_binary(cfg.imu_path);
    if (cfg.imu_enabled && !imu_entries.empty()) {
        // Convert the raw bin to the internal FLU / m/s^2 convention in place
        // (mirrors wnoj_ekf_lio_bag_runner.cpp). Legacy configs keep the
        // defaults ("frd"/"ms2") and are numerically unchanged.
        const double acc_scale = (cfg.accel_input_unit == "g") ? G_m_s2 : 1.0;
        const bool flip = (cfg.imu_convention != "flu");
        for (auto &e : imu_entries) {
            if (flip) {
                e.ang_vel_y = -e.ang_vel_y;  e.ang_vel_z = -e.ang_vel_z;
                e.acc_y     = -e.acc_y;      e.acc_z     = -e.acc_z;
            }
            e.acc_x *= acc_scale;  e.acc_y *= acc_scale;  e.acc_z *= acc_scale;
        }
        printf("IMU load convention: imu_convention=%s accel_input_unit=%s\n",
               cfg.imu_convention.c_str(), cfg.accel_input_unit.c_str());
    }
    LidarFileIndex lidar_idx = scan_lidar_dir(cfg.lidar_dir);
    if ((cfg.imu_enabled && imu_entries.empty()) || lidar_idx.size() == 0) return 1;
    printf("Found %zu lidar files (lazy-load, data read per-frame)\n", lidar_idx.size());
    if (cfg.skip_scans > 0 && (size_t)cfg.skip_scans < lidar_idx.size()) {
        lidar_idx.erase_first(cfg.skip_scans);
        printf("Skipped first %d scans, %zu remaining\n", cfg.skip_scans, lidar_idx.size());
    }
    if (cfg.max_scans > 0 && (size_t)cfg.max_scans < lidar_idx.size())
        lidar_idx.resize(cfg.max_scans);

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
    if (scan_idx < lidar_idx.size()) {
        has_next_scan = read_lidar_bin(lidar_idx.path(scan_idx), next_cloud, lidar_begin, lidar_end, cfg);
    }

    auto imu_time = [&](size_t i) { return imu_entries[i].ts_ns * 1e-9 + cfg.imu_time_offset_s; };

    // Skip to first IMU entry that's before first lidar scan (if possible)
    if (has_next_scan) {
        while (imu_idx < imu_entries.size() &&
               imu_time(imu_idx) < lidar_end)
            imu_idx++;
        if (imu_idx > 0)
            imu_idx--;  // start just before lidar
    }


    // Helper: one IMU EKF update step
    auto imu_update_step = [&](int idx) {
        auto t0 = chrono::steady_clock::now();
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
    if (cfg.imu_enabled) g_state.last_time = imu_time(0);

    while (!g_flg_exit) {
        // Load next scan if needed (bad file → skip and retry; no virtual
        // clock is involved, so skipping cannot corrupt timing).
        while (!has_next_scan && scan_idx < lidar_idx.size()) {
            has_next_scan = read_lidar_bin(lidar_idx.path(scan_idx), next_cloud,
                                           lidar_begin, lidar_end, cfg);
            if (!has_next_scan) scan_idx++;
        }
        if (!has_next_scan) break;   // all scans exhausted → done

        double imu_t   = (cfg.imu_enabled && imu_idx + 1 < imu_entries.size())
                         ? imu_time(imu_idx + 1) : INFINITY;
        double lidar_t = lidar_end;

        if (lidar_t <= imu_t) {
            // Record wall-clock at start of LiDAR processing (AFTER file read,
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

            // Pre-read next lidar file (I/O overhead, timed separately)
            g_t_read_lidar = 0.0;
            if (scan_idx < lidar_idx.size()) {
                auto t_io0 = chrono::steady_clock::now();
                has_next_scan = read_lidar_bin(lidar_idx.path(scan_idx), next_cloud, lidar_begin, lidar_end, cfg);
                g_t_read_lidar = chrono::duration<double>(chrono::steady_clock::now() - t_io0).count();
            }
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
