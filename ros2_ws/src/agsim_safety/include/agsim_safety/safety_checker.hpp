// AgSim safety checker: pure C++17 logic (no ROS), unit tested with gtest.
//
// Rules (all distances in metres, map frame, REP-103):
//  * ground-ground separation: clearance = |p_a - p_b|_xy - (r_a + r_b) < min_sep_ground
//  * drone-drone separation:   clearance = |p_a - p_b|_3d - (r_a + r_b) < min_sep_drone
//  * drone-ground vertical:    if |p_d - p_g|_xy < r_d + r_g + xy_margin and the drone is airborne
//                              (z_d - z_g > airborne_min) : clearance = z_d - (z_g + h_g) < min_vertical_clearance
//  * geofence:                 x,y outside [xmin,xmax]x[ymin,ymax] or z > max_altitude
//  * speed:                    |v| > speed_factor * max_speed   (only if max_speed > 0)
//
// Modes:
//  * "approach" (default): a robot involved in a proximity / geofence violation is e-stopped
//    only while it is moving *toward* the hazard (approach speed > approach_eps). It may always
//    move away, so robots that spawn close never deadlock. Acts as a collision barrier.
//  * "latch": every robot involved is e-stopped until its clearance exceeds limit + hysteresis
//    (geofence: back inside by hysteresis). Conservative; may deadlock (documented).
// Speed violations always e-stop for that tick.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace agsim_safety {

struct Robot {
  std::string id;
  std::string kind;                 // "drone" -> aerial; anything else -> ground
  std::array<double, 6> pose{};     // x,y,z,roll,pitch,yaw (TRUE)
  std::array<double, 6> twist{};    // vx,vy,vz (BODY frame), wx,wy,wz
  double radius = 0.5;              // horizontal footprint radius
  double height = 1.0;              // top of body above base z
  double max_speed = 0.0;
  bool is_drone() const { return kind == "drone"; }
};

struct Params {
  double min_sep_ground = 0.5;
  double min_sep_drone = 1.5;
  double min_vertical_clearance = 2.0;
  double xy_margin = 0.5;
  double airborne_min = 0.3;
  double hysteresis = 0.3;
  double xmin = -1e9, ymin = -1e9, xmax = 1e9, ymax = 1e9;
  double max_altitude = 1e9;
  double speed_factor = 1.2;
  double approach_eps = 0.02;
  bool enable_geofence = true;
  bool enable_speed = true;
  bool latch = false;               // mode "latch" vs "approach"
};

enum class Type : uint8_t { SEPARATION_GROUND = 0, SEPARATION_DRONE = 1, VERTICAL_CLEARANCE = 2,
                            GEOFENCE = 3, SPEED = 4 };

struct Violation {
  Type type;
  std::string a, b;
  double value, limit;
  std::string description;
};

struct Result {
  std::vector<Violation> violations;
  std::map<std::string, bool> estop;   // every robot id -> e-stopped?
};

using Vec3 = std::array<double, 3>;

inline Vec3 world_velocity(const Robot& r) {
  const double cr = std::cos(r.pose[3]), sr = std::sin(r.pose[3]);
  const double cp = std::cos(r.pose[4]), sp = std::sin(r.pose[4]);
  const double cy = std::cos(r.pose[5]), sy = std::sin(r.pose[5]);
  const double R[3][3] = {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                          {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                          {-sp, cp * sr, cp * cr}};
  Vec3 v{};
  for (int i = 0; i < 3; ++i) v[i] = R[i][0] * r.twist[0] + R[i][1] * r.twist[1] + R[i][2] * r.twist[2];
  return v;
}

// Speed of `r` toward point `target` (projected on dims: xy only if !use_z).
inline double approach_speed(const Robot& r, const Vec3& target, bool use_z) {
  Vec3 d{target[0] - r.pose[0], target[1] - r.pose[1], use_z ? target[2] - r.pose[2] : 0.0};
  const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  const Vec3 v = world_velocity(r);
  if (n < 1e-9) return std::sqrt(v[0] * v[0] + v[1] * v[1] + (use_z ? v[2] * v[2] : 0.0));
  return (v[0] * d[0] + v[1] * d[1] + (use_z ? v[2] * d[2] : 0.0)) / n;
}

class SafetyChecker {
 public:
  explicit SafetyChecker(Params p = {}) : p_(p) {}
  Params& params() { return p_; }
  const std::set<std::string>& latched() const { return latched_; }

  Result check(const std::vector<Robot>& rs) {
    Result res;
    std::set<std::string> stop;
    std::map<std::string, double> latch_need;   // id -> clearance margin still violating (latch mode)
    for (const auto& r : rs) res.estop[r.id] = false;
    const size_t n = rs.size();
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) pair(rs[i], rs[j], res, stop);
    }
    for (const auto& r : rs) single(r, res, stop);
    if (p_.latch) {
      // keep latched robots stopped until every involved clearance recovers by hysteresis
      std::set<std::string> still;
      for (const auto& id : latched_) if (!recovered(id, rs)) still.insert(id);
      for (const auto& id : stop) still.insert(id);
      latched_ = still;
      for (const auto& id : latched_) res.estop[id] = true;
    } else {
      for (const auto& id : stop) res.estop[id] = true;
    }
    return res;
  }

 private:
  Params p_;
  std::set<std::string> latched_;

  static Vec3 pos(const Robot& r) { return {r.pose[0], r.pose[1], r.pose[2]}; }
  static double dxy(const Robot& a, const Robot& b) {
    return std::hypot(a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]);
  }
  static double d3(const Robot& a, const Robot& b) {
    return std::sqrt(std::pow(a.pose[0] - b.pose[0], 2) + std::pow(a.pose[1] - b.pose[1], 2) +
                     std::pow(a.pose[2] - b.pose[2], 2));
  }

  void flag(const Robot& r, const Vec3& hazard, bool use_z, std::set<std::string>& stop) const {
    if (p_.latch || approach_speed(r, hazard, use_z) > p_.approach_eps) stop.insert(r.id);
  }

  void pair(const Robot& a, const Robot& b, Result& res, std::set<std::string>& stop) const {
    if (!a.is_drone() && !b.is_drone()) {
      const double c = dxy(a, b) - (a.radius + b.radius);
      if (c < p_.min_sep_ground) {
        res.violations.push_back({Type::SEPARATION_GROUND, a.id, b.id, c, p_.min_sep_ground,
                                  "ground robots too close"});
        flag(a, pos(b), false, stop);
        flag(b, pos(a), false, stop);
      }
    } else if (a.is_drone() && b.is_drone()) {
      const double c = d3(a, b) - (a.radius + b.radius);
      if (c < p_.min_sep_drone) {
        res.violations.push_back({Type::SEPARATION_DRONE, a.id, b.id, c, p_.min_sep_drone,
                                  "drones too close"});
        flag(a, pos(b), true, stop);
        flag(b, pos(a), true, stop);
      }
    } else {
      const Robot& d = a.is_drone() ? a : b;
      const Robot& g = a.is_drone() ? b : a;
      if (d.pose[2] - g.pose[2] <= p_.airborne_min) {
        // landed drone: treat as ground-ground footprint check
        const double c = dxy(d, g) - (d.radius + g.radius);
        if (c < p_.min_sep_ground) {
          res.violations.push_back({Type::SEPARATION_GROUND, d.id, g.id, c, p_.min_sep_ground,
                                    "landed drone too close to ground robot"});
          flag(d, pos(g), false, stop);
          flag(g, pos(d), false, stop);
        }
        return;
      }
      if (dxy(d, g) < d.radius + g.radius + p_.xy_margin) {
        const double c = d.pose[2] - (g.pose[2] + g.height);
        if (c < p_.min_vertical_clearance) {
          res.violations.push_back({Type::VERTICAL_CLEARANCE, d.id, g.id, c, p_.min_vertical_clearance,
                                    "drone above ground robot with insufficient clearance"});
          Vec3 top{g.pose[0], g.pose[1], g.pose[2] + g.height};
          flag(d, top, true, stop);
          flag(g, pos(d), false, stop);
        }
      }
    }
  }

  void single(const Robot& r, Result& res, std::set<std::string>& stop) const {
    if (p_.enable_geofence) {
      const double out = std::max({p_.xmin - r.pose[0], r.pose[0] - p_.xmax, p_.ymin - r.pose[1],
                                   r.pose[1] - p_.ymax, r.pose[2] - p_.max_altitude});
      if (out > 0.0) {
        res.violations.push_back({Type::GEOFENCE, r.id, "", out, 0.0, "outside geofence"});
        // hazard direction: further outside; "toward" = toward the nearest outside point
        const Vec3 c{std::clamp(r.pose[0], p_.xmin, p_.xmax), std::clamp(r.pose[1], p_.ymin, p_.ymax),
                     std::min(r.pose[2], p_.max_altitude)};
        // approaching hazard == moving away from the clamped inside point
        if (p_.latch || -approach_speed(r, c, true) > p_.approach_eps) stop.insert(r.id);
      }
    }
    if (p_.enable_speed && r.max_speed > 0.0) {
      const Vec3 v = world_velocity(r);
      const double s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (s > p_.speed_factor * r.max_speed) {
        res.violations.push_back({Type::SPEED, r.id, "", s, p_.speed_factor * r.max_speed, "overspeed"});
        stop.insert(r.id);
      }
    }
  }

  bool recovered(const std::string& id, const std::vector<Robot>& rs) const {
    const Robot* me = nullptr;
    for (const auto& r : rs) if (r.id == id) me = &r;
    if (!me) return true;
    const double h = p_.hysteresis;
    for (const auto& o : rs) {
      if (o.id == id) continue;
      if (!me->is_drone() && !o.is_drone()) {
        if (dxy(*me, o) - me->radius - o.radius < p_.min_sep_ground + h) return false;
      } else if (me->is_drone() && o.is_drone()) {
        if (d3(*me, o) - me->radius - o.radius < p_.min_sep_drone + h) return false;
      } else {
        const Robot& d = me->is_drone() ? *me : o;
        const Robot& g = me->is_drone() ? o : *me;
        if (d.pose[2] - g.pose[2] <= p_.airborne_min) {
          if (dxy(d, g) - d.radius - g.radius < p_.min_sep_ground + h) return false;
        } else if (dxy(d, g) < d.radius + g.radius + p_.xy_margin + h &&
                   d.pose[2] - (g.pose[2] + g.height) < p_.min_vertical_clearance + h) {
          return false;
        }
      }
    }
    if (p_.enable_geofence) {
      const auto& q = me->pose;
      if (q[0] < p_.xmin + h || q[0] > p_.xmax - h || q[1] < p_.ymin + h || q[1] > p_.ymax - h ||
          q[2] > p_.max_altitude - h)
        return false;
    }
    return true;
  }
};

}  // namespace agsim_safety
