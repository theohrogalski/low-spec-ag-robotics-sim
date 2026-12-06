#include <gtest/gtest.h>

#include "agsim_safety/safety_checker.hpp"

using agsim_safety::Params;
using agsim_safety::Robot;
using agsim_safety::SafetyChecker;
using agsim_safety::Type;

static Robot R(const std::string& id, const std::string& kind, double x, double y, double z,
               double vx = 0, double vy = 0, double vz = 0, double yaw = 0) {
  Robot r;
  r.id = id; r.kind = kind;
  r.pose = {x, y, z, 0, 0, yaw};
  r.twist = {vx, vy, vz, 0, 0, 0};
  r.radius = 0.5; r.height = 1.0; r.max_speed = 2.0;
  return r;
}

TEST(Safety, GroundSeparatedNoEstop) {
  SafetyChecker c;
  auto res = c.check({R("a", "small_4w", 0, 0, 0, 1), R("b", "tank", 3, 0, 0, -1)});
  EXPECT_TRUE(res.violations.empty());
  EXPECT_FALSE(res.estop["a"]);
  EXPECT_FALSE(res.estop["b"]);
}

TEST(Safety, GroundApproachingCloseEstopsBoth) {
  SafetyChecker c;   // clearance = 1.2 - 1.0 = 0.2 < 0.5
  auto res = c.check({R("a", "small_4w", 0, 0, 0, 1), R("b", "tank", 1.2, 0, 0, -1)});
  ASSERT_EQ(res.violations.size(), 1u);
  EXPECT_EQ(res.violations[0].type, Type::SEPARATION_GROUND);
  EXPECT_NEAR(res.violations[0].value, 0.2, 1e-9);
  EXPECT_TRUE(res.estop["a"]);
  EXPECT_TRUE(res.estop["b"]);
}

TEST(Safety, ApproachModeLetsRobotsLeave) {
  SafetyChecker c;   // a moves away (-x), b stationary
  auto res = c.check({R("a", "small_4w", 0, 0, 0, -1), R("b", "tank", 1.2, 0, 0, 0)});
  EXPECT_EQ(res.violations.size(), 1u);
  EXPECT_FALSE(res.estop["a"]);
  EXPECT_FALSE(res.estop["b"]);
}

TEST(Safety, BodyFrameVelocityRotated) {
  SafetyChecker c;   // a faces +y (yaw=pi/2) driving body-forward toward b at (0,1.2)
  auto res = c.check({R("a", "small_4w", 0, 0, 0, 1, 0, 0, M_PI / 2), R("b", "tank", 0, 1.2, 0)});
  EXPECT_TRUE(res.estop["a"]);
  EXPECT_FALSE(res.estop["b"]);
}

TEST(Safety, LatchModeHysteresis) {
  Params p; p.latch = true;
  SafetyChecker c(p);
  EXPECT_TRUE(c.check({R("a", "tank", 0, 0, 0), R("b", "tank", 1.2, 0, 0)}).estop["a"]);
  // clearance 0.6 > 0.5 but < 0.5+0.3 hysteresis: still latched
  EXPECT_TRUE(c.check({R("a", "tank", 0, 0, 0), R("b", "tank", 1.6, 0, 0)}).estop["a"]);
  EXPECT_FALSE(c.check({R("a", "tank", 0, 0, 0), R("b", "tank", 2.0, 0, 0)}).estop["a"]);
}

TEST(Safety, DroneDrone3D) {
  SafetyChecker c;   // 3D clearance = 2.0 - 1.0 = 1.0 < 1.5
  auto res = c.check({R("d1", "drone", 0, 0, 5, 0, 0, 1), R("d2", "drone", 0, 0, 7)});
  ASSERT_EQ(res.violations.size(), 1u);
  EXPECT_EQ(res.violations[0].type, Type::SEPARATION_DRONE);
  EXPECT_TRUE(res.estop["d1"]);
  EXPECT_FALSE(res.estop["d2"]);
  // same xy but 3 m vertical separation -> fine
  EXPECT_TRUE(c.check({R("d1", "drone", 0, 0, 4, 0, 0, 1), R("d2", "drone", 0, 0, 7)}).violations.empty());
}

TEST(Safety, DroneAboveGroundVerticalClearance) {
  SafetyChecker c;   // drone at 2.5 over a 1 m tall robot: clearance 1.5 < 2.0, descending
  auto res = c.check({R("d", "drone", 0.2, 0, 2.5, 0, 0, -0.5), R("g", "small_4w", 0, 0, 0)});
  ASSERT_EQ(res.violations.size(), 1u);
  EXPECT_EQ(res.violations[0].type, Type::VERTICAL_CLEARANCE);
  EXPECT_NEAR(res.violations[0].value, 1.5, 1e-9);
  EXPECT_TRUE(res.estop["d"]);
  // drone high enough
  EXPECT_TRUE(c.check({R("d", "drone", 0.2, 0, 3.5, 0, 0, -0.5), R("g", "small_4w", 0, 0, 0)}).violations.empty());
  // laterally far away
  EXPECT_TRUE(c.check({R("d", "drone", 5, 0, 1.5, 0, 0, -0.5), R("g", "small_4w", 0, 0, 0)}).violations.empty());
}

TEST(Safety, LandedDroneUsesFootprint) {
  SafetyChecker c;
  EXPECT_TRUE(c.check({R("d", "drone", 3, 0, 0), R("g", "small_4w", 0, 0, 0)}).violations.empty());
}

TEST(Safety, GeofenceAndSpeed) {
  Params p; p.xmin = 0; p.ymin = 0; p.xmax = 10; p.ymax = 10; p.max_altitude = 8;
  SafetyChecker c(p);
  auto res = c.check({R("a", "tank", 10.5, 5, 0, 1)});      // outside, moving further out
  ASSERT_EQ(res.violations.size(), 1u);
  EXPECT_EQ(res.violations[0].type, Type::GEOFENCE);
  EXPECT_TRUE(res.estop["a"]);
  EXPECT_FALSE(c.check({R("a", "tank", 10.5, 5, 0, -1)}).estop["a"]);  // returning inside: allowed
  EXPECT_TRUE(c.check({R("d", "drone", 5, 5, 9, 0, 0, 1)}).estop["d"]);  // above ceiling, climbing
  auto sp = c.check({R("a", "tank", 5, 5, 0, 3.0)});        // 3 > 1.2*2
  ASSERT_EQ(sp.violations.size(), 1u);
  EXPECT_EQ(sp.violations[0].type, Type::SPEED);
  EXPECT_TRUE(sp.estop["a"]);
}
