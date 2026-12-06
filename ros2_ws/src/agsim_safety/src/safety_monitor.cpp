// agsim_safety/safety_monitor: high-rate C++ safety monitor for the AgSim fleet.
//
// Subscribes  /fleet/status   (agsim_interfaces/FleetStatus, TRUE poses from the sim)
// Publishes   /<rid>/estop    (std_msgs/Bool, reliable + transient_local; on change and every
//                              republish_period s)
//             /safety/violations (agsim_interfaces/SafetyViolations, every status message)
//             /safety/markers (visualization_msgs/MarkerArray, red spheres on violating robots)
// See include/agsim_safety/safety_checker.hpp for the rules and modes.
#include <chrono>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "agsim_interfaces/msg/fleet_status.hpp"
#include "agsim_interfaces/msg/safety_violations.hpp"
#include "agsim_safety/safety_checker.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

using agsim_interfaces::msg::FleetStatus;
using agsim_interfaces::msg::SafetyViolation;
using agsim_interfaces::msg::SafetyViolations;

class SafetyMonitor : public rclcpp::Node {
 public:
  SafetyMonitor() : Node("agsim_safety_monitor") {
    agsim_safety::Params p;
    p.min_sep_ground = declare_parameter("min_sep_ground", p.min_sep_ground);
    p.min_sep_drone = declare_parameter("min_sep_drone", p.min_sep_drone);
    p.min_vertical_clearance = declare_parameter("min_vertical_clearance", p.min_vertical_clearance);
    p.xy_margin = declare_parameter("xy_margin", p.xy_margin);
    p.airborne_min = declare_parameter("airborne_min", p.airborne_min);
    p.hysteresis = declare_parameter("hysteresis", p.hysteresis);
    auto gf = declare_parameter("geofence", std::vector<double>{-1e9, -1e9, 1e9, 1e9});
    if (gf.size() == 4) { p.xmin = gf[0]; p.ymin = gf[1]; p.xmax = gf[2]; p.ymax = gf[3]; }
    p.max_altitude = declare_parameter("max_altitude", 1e9);
    p.speed_factor = declare_parameter("speed_factor", p.speed_factor);
    p.approach_eps = declare_parameter("approach_eps", p.approach_eps);
    p.enable_geofence = declare_parameter("enable_geofence", true);
    p.enable_speed = declare_parameter("enable_speed", true);
    p.latch = declare_parameter("mode", std::string("approach")) == "latch";
    republish_ = declare_parameter("republish_period", 0.5);
    checker_ = agsim_safety::SafetyChecker(p);

    estop_qos_ = rclcpp::QoS(1).reliable().transient_local();
    sub_ = create_subscription<FleetStatus>(
        "/fleet/status", rclcpp::QoS(10).reliable(),
        [this](FleetStatus::ConstSharedPtr m) { on_status(*m); });
    viol_pub_ = create_publisher<SafetyViolations>("/safety/violations", 10);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/safety/markers", 2);
    timer_ = create_wall_timer(std::chrono::duration<double>(republish_), [this] { republish(); });
    RCLCPP_INFO(get_logger(), "safety monitor up (mode=%s, ground %.2f m, drone %.2f m, vertical %.2f m)",
                p.latch ? "latch" : "approach", p.min_sep_ground, p.min_sep_drone,
                p.min_vertical_clearance);
  }

 private:
  void on_status(const FleetStatus& m) {
    std::vector<agsim_safety::Robot> rs;
    rs.reserve(m.robots.size());
    for (const auto& s : m.robots) {
      agsim_safety::Robot r;
      r.id = s.robot_id;
      r.kind = s.kind;
      for (int i = 0; i < 6; ++i) { r.pose[i] = s.pose[i]; r.twist[i] = s.twist[i]; }
      r.radius = s.footprint_radius;
      r.height = s.height;
      r.max_speed = s.max_speed;
      rs.push_back(r);
    }
    auto res = checker_.check(rs);
    for (const auto& [id, stop] : res.estop) {
      auto it = state_.find(id);
      if (it == state_.end() || it->second != stop) {
        state_[id] = stop;
        publish_estop(id, stop);
        if (stop) RCLCPP_WARN(get_logger(), "E-STOP %s", id.c_str());
        else RCLCPP_INFO(get_logger(), "release %s", id.c_str());
      }
    }
    SafetyViolations out;
    out.header = m.header;
    for (const auto& v : res.violations) {
      SafetyViolation sv;
      sv.type = static_cast<uint8_t>(v.type);
      sv.robot_a = v.a; sv.robot_b = v.b; sv.value = v.value; sv.limit = v.limit;
      sv.description = v.description;
      out.violations.push_back(sv);
    }
    visualization_msgs::msg::MarkerArray ma;
    int k = 0;
    for (const auto& r : rs) {
      visualization_msgs::msg::Marker mk;
      mk.header.frame_id = "map";
      mk.header.stamp = m.header.stamp;
      mk.ns = "estop"; mk.id = k++;
      mk.type = visualization_msgs::msg::Marker::SPHERE;
      const bool stop = res.estop[r.id];
      mk.action = stop ? visualization_msgs::msg::Marker::ADD : visualization_msgs::msg::Marker::DELETE;
      if (stop) out.estopped.push_back(r.id);
      mk.pose.position.x = r.pose[0]; mk.pose.position.y = r.pose[1]; mk.pose.position.z = r.pose[2];
      mk.pose.orientation.w = 1.0;
      mk.scale.x = mk.scale.y = mk.scale.z = 2.0 * r.radius + 0.4;
      mk.color.r = 1.0; mk.color.a = 0.35;
      ma.markers.push_back(mk);
    }
    viol_pub_->publish(out);
    marker_pub_->publish(ma);
    ++n_checks_;
  }

  void publish_estop(const std::string& id, bool v) {
    auto it = estop_pubs_.find(id);
    if (it == estop_pubs_.end()) {
      it = estop_pubs_.emplace(id, create_publisher<std_msgs::msg::Bool>("/" + id + "/estop", estop_qos_)).first;
    }
    std_msgs::msg::Bool b;
    b.data = v;
    it->second->publish(b);
  }

  void republish() {
    for (const auto& [id, v] : state_) publish_estop(id, v);
  }

  agsim_safety::SafetyChecker checker_;
  rclcpp::QoS estop_qos_{1};
  double republish_ = 0.5;
  uint64_t n_checks_ = 0;
  std::unordered_map<std::string, bool> state_;
  std::unordered_map<std::string, rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr> estop_pubs_;
  rclcpp::Subscription<FleetStatus>::SharedPtr sub_;
  rclcpp::Publisher<SafetyViolations>::SharedPtr viol_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SafetyMonitor>());
  rclcpp::shutdown();
  return 0;
}
