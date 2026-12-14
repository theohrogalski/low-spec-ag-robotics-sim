// AgSim native ray caster (perf team). Plain C ABI, loaded with ctypes.
//
// Exact semantics of the numpy oracle agsim.sensors.raycast.cast_rays:
// float64 throughout, same operation order, built with -ffp-contract=off and
// no fast-math so results match the oracle to ~1 ulp. Uniform-grid
// acceleration (static grid built in Python by accel.py; fruit grid built
// here per call with an O(N) counting sort), OpenMP over rays.
//
// Hit kinds: 0 none, 1 ground, 2 foliage, 3 branch(capsule), 4 box, 5 fruit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double GOLDEN = 0.6180339887498949;

struct Grid {
  double lo[3];
  double cs[3];
  int64_t dims[3];
  const int64_t* start;
  const int32_t* items;
  int64_t n_items;
};

inline bool sphere(double ox, double oy, double oz, double dx, double dy, double dz,
                   double cx, double cy, double cz, double r, double& t0, double& t1) {
  const double ocx = ox - cx, ocy = oy - cy, ocz = oz - cz;
  const double b = dx * ocx + dy * ocy + dz * ocz;
  const double cc = (ocx * ocx + ocy * ocy + ocz * ocz) - r * r;
  const double disc = b * b - cc;
  if (disc >= 0.0) {
    const double sq = std::sqrt(disc);
    t0 = -b - sq;
    t1 = -b + sq;
    return true;
  }
  return false;
}

inline double solid_sphere_t(double ox, double oy, double oz, double dx, double dy, double dz,
                             double cx, double cy, double cz, double r) {
  double t0, t1;
  if (!sphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r, t0, t1)) return INF;
  if (t0 >= 0.0) return t0;
  if (t1 >= 0.0) return 0.0;
  return INF;
}

inline double capsule_t(double ox, double oy, double oz, double dx, double dy, double dz,
                        const double* A, const double* B, double r) {
  const double ax = A[0], ay = A[1], az = A[2], bx = B[0], by = B[1], bz = B[2];
  const double bax = bx - ax, bay = by - ay, baz = bz - az;
  const double baba = bax * bax + bay * bay + baz * baz;
  const double oax = ox - ax, oay = oy - ay, oaz = oz - az;
  const double bard = bax * dx + bay * dy + baz * dz;
  const double baoa = bax * oax + bay * oay + baz * oaz;
  const double rdoa = dx * oax + dy * oay + dz * oaz;
  const double oaoa = oax * oax + oay * oay + oaz * oaz;
  const double a = baba - bard * bard;
  const double b = baba * rdoa - baoa * bard;
  const double c = baba * oaoa - baoa * baoa - (r * r) * baba;
  const double h = b * b - a * c;
  double t = INF;
  if (h >= 0.0 && std::fabs(a) > 1e-12) {
    const double th = (-b - std::sqrt(h)) / a;
    const double y = baoa + th * bard;
    if (y > 0.0 && y < baba && th >= 0.0) t = th;
  }
  double tc = solid_sphere_t(ox, oy, oz, dx, dy, dz, ax, ay, az, r);
  if (tc < t) t = tc;
  tc = solid_sphere_t(ox, oy, oz, dx, dy, dz, bx, by, bz, r);
  if (tc < t) t = tc;
  return t;
}

inline void slab(double o, double d, double lo, double hi, double& tmin, double& tmax) {
  const double dd = std::fabs(d) < 1e-12 ? 1e-12 : d;  // oracle quirk: sign lost
  const double inv = 1.0 / dd;
  const double t1 = (lo - o) * inv, t2 = (hi - o) * inv;
  tmin = std::max(tmin, std::min(t1, t2));
  tmax = std::min(tmax, std::max(t1, t2));
}

inline double box_t(double ox, double oy, double oz, double dx, double dy, double dz,
                    const double* lo, const double* hi) {
  double tmin = -INF, tmax = INF;
  slab(ox, dx, lo[0], hi[0], tmin, tmax);
  slab(oy, dy, lo[1], hi[1], tmin, tmax);
  slab(oz, dz, lo[2], hi[2], tmin, tmax);
  const double t0 = std::max(tmin, 0.0);
  return tmax >= t0 ? t0 : INF;
}

struct DDA {
  int64_t i[3];
  int s[3];
  double tn[3], td[3];
};

// Clip ray to grid AABB, set start cell. Returns false if the ray misses.
inline bool dda_init(const double* o, const double* d, const Grid& g, double& tstart, DDA& s) {
  double tn = 0.0, tf = INF;
  for (int k = 0; k < 3; ++k) {
    const double lo = g.lo[k], hi = g.lo[k] + g.cs[k] * g.dims[k];
    if (d[k] != 0.0) {
      double t1 = (lo - o[k]) / d[k], t2 = (hi - o[k]) / d[k];
      if (t1 > t2) std::swap(t1, t2);
      tn = std::max(tn, t1);
      tf = std::min(tf, t2);
    } else if (o[k] < lo || o[k] > hi) {
      return false;
    }
  }
  if (!(tf >= tn)) return false;
  tstart = tn;
  for (int k = 0; k < 3; ++k) {
    int64_t c = (int64_t)std::floor(((o[k] + tn * d[k]) - g.lo[k]) / g.cs[k]);
    c = std::min<int64_t>(std::max<int64_t>(c, 0), g.dims[k] - 1);
    s.i[k] = c;
    if (d[k] > 0.0) {
      s.s[k] = 1;
      s.tn[k] = ((g.lo[k] + (c + 1) * g.cs[k]) - o[k]) / d[k];
      s.td[k] = g.cs[k] / d[k];
    } else if (d[k] < 0.0) {
      s.s[k] = -1;
      s.tn[k] = ((g.lo[k] + c * g.cs[k]) - o[k]) / d[k];
      s.td[k] = -g.cs[k] / d[k];
    } else {
      s.s[k] = 0;
      s.tn[k] = INF;
      s.td[k] = INF;
    }
  }
  return true;
}

inline double dda_exit(const DDA& s) { return std::min(s.tn[0], std::min(s.tn[1], s.tn[2])); }

inline bool dda_step(DDA& s, const Grid& g) {
  int k = (s.tn[0] <= s.tn[1] && s.tn[0] <= s.tn[2]) ? 0 : (s.tn[1] <= s.tn[2] ? 1 : 2);
  if (s.s[k] == 0) return false;
  s.i[k] += s.s[k];
  if (s.i[k] < 0 || s.i[k] >= g.dims[k]) return false;
  s.tn[k] += s.td[k];
  return true;
}

inline int64_t cell_of(const DDA& s, const Grid& g) {
  return s.i[0] + g.dims[0] * (s.i[1] + g.dims[1] * s.i[2]);
}

void build_grid(int64_t N, const double* fp, const double* fr, Grid& g,
                std::vector<int64_t>& start, std::vector<int32_t>& items, double pad) {
  const int64_t ncell = g.dims[0] * g.dims[1] * g.dims[2];
  start.assign(ncell + 1, 0);
  std::vector<int64_t> rng(6 * N);
  for (int64_t i = 0; i < N; ++i) {
    bool ok = true;
    const double ar = std::fabs(fr[i]);
    for (int k = 0; k < 3; ++k) {
      const double a = ((fp[3 * i + k] - ar - pad) - g.lo[k]) / g.cs[k];
      const double b = ((fp[3 * i + k] + ar + pad) - g.lo[k]) / g.cs[k];
      if (!std::isfinite(a) || !std::isfinite(b)) { ok = false; break; }
      rng[6 * i + k] = std::min<int64_t>(std::max<int64_t>((int64_t)std::floor(a), 0), g.dims[k] - 1);
      rng[6 * i + 3 + k] = std::min<int64_t>(std::max<int64_t>((int64_t)std::floor(b), 0), g.dims[k] - 1);
    }
    if (!ok) { for (int k = 0; k < 3; ++k) { rng[6 * i + k] = 1; rng[6 * i + 3 + k] = 0; } continue; }  // empty on all axes
    for (int64_t z = rng[6 * i + 2]; z <= rng[6 * i + 5]; ++z)
      for (int64_t y = rng[6 * i + 1]; y <= rng[6 * i + 4]; ++y)
        for (int64_t x = rng[6 * i]; x <= rng[6 * i + 3]; ++x)
          start[x + g.dims[0] * (y + g.dims[1] * z) + 1]++;
  }
  for (int64_t c = 0; c < ncell; ++c) start[c + 1] += start[c];
  items.resize(start[ncell]);
  std::vector<int64_t> cur(start.begin(), start.end() - 1);
  for (int64_t i = 0; i < N; ++i)
    for (int64_t z = rng[6 * i + 2]; z <= rng[6 * i + 5]; ++z)
      for (int64_t y = rng[6 * i + 1]; y <= rng[6 * i + 4]; ++y)
        for (int64_t x = rng[6 * i]; x <= rng[6 * i + 3]; ++x)
          items[cur[x + g.dims[0] * (y + g.dims[1] * z)]++] = (int32_t)i;
  g.start = start.data();
  g.items = items.data();
  g.n_items = (int64_t)items.size();
}

}  // namespace

extern "C" {

int agsim_raycast_abi_version() { return 1; }

int agsim_max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// Static grid: g_* arrays (n_static_items == 0 => no static traversal).
// Fruit grid layout (f_lo, f_cs, f_dims, f_pad) chosen in Python; built here.
int agsim_cast_rays(int64_t R, const double* o, const double* d, const double* mr,
                    const double* u, double ground_z,
                    int64_t S, const double* sc, const double* sr, const double* kext,
                    int64_t C, const double* cp0, const double* cp1, const double* cr,
                    int64_t B, const double* blo, const double* bhi,
                    const double* g_lo, const double* g_cs, const int64_t* g_dims,
                    const int64_t* g_start, const int32_t* g_items, int64_t g_n_items,
                    int64_t F, const double* fp, const double* fr,
                    const double* f_lo, const double* f_cs, const int64_t* f_dims, double f_pad,
                    double* out_d, int8_t* out_k, int32_t* out_i, int nthreads) {
  (void)B;
  Grid gs{};
  for (int k = 0; k < 3; ++k) { gs.lo[k] = g_lo[k]; gs.cs[k] = g_cs[k]; gs.dims[k] = g_dims[k]; }
  gs.start = g_start; gs.items = g_items; gs.n_items = g_n_items;

  Grid gf{};
  std::vector<int64_t> fstart;
  std::vector<int32_t> fitems;
  if (F > 0 && f_lo != nullptr) {
    for (int k = 0; k < 3; ++k) { gf.lo[k] = f_lo[k]; gf.cs[k] = f_cs[k]; gf.dims[k] = f_dims[k]; }
    build_grid(F, fp, fr, gf, fstart, fitems, f_pad);
  }
  const int64_t SC = S + C;
#ifdef _OPENMP
  if (nthreads <= 0) nthreads = omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads)
#endif
  for (int64_t i = 0; i < R; ++i) {
    const double* oi = o + 3 * i;
    const double* di = d + 3 * i;
    const double ox = oi[0], oy = oi[1], oz = oi[2], dx = di[0], dy = di[1], dz = di[2];
    const double mri = mr[i];
    out_d[i] = INF; out_k[i] = 0; out_i[i] = -1;
    if (!(std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz) &&
          std::isfinite(ox) && std::isfinite(oy) && std::isfinite(oz)))
      continue;
    const double ui = u[i];
    double tg = INF;
    if (dz < -1e-12) {
      tg = (ground_z - oz) / dz;
      if (!(tg >= 0.0)) tg = INF;
    }
    double tf = INF, tc = INF, tb = INF, tr = INF;
    int32_t jf = -1, jc = -1, jb = -1, jr = -1;
    double limit = std::min(tg, mri);
    DDA s;
    double t0g;
    if (gs.n_items > 0 && dda_init(oi, di, gs, t0g, s) && t0g <= limit) {
      for (;;) {
        const int64_t cell = cell_of(s, gs);
        for (int64_t p = gs.start[cell]; p < gs.start[cell + 1]; ++p) {
          const int64_t it = gs.items[p];
          if (it < S) {
            const int32_t j = (int32_t)it;
            double t0, t1;
            if (sphere(ox, oy, oz, dx, dy, dz, sc[3 * j], sc[3 * j + 1], sc[3 * j + 2], sr[j], t0, t1)
                && t1 > 0.0) {
              const double tin = std::max(t0, 0.0);
              const double L = t1 - tin;
              const double x = ui + GOLDEN * (double)(j + 1);
              const double uij = x - std::floor(x);   // == np.mod(x, 1.0)
              const double pblock = 1.0 - std::exp(-kext[j] * L);
              if (uij < pblock) {
                const double th = tin - std::log1p(-uij) / kext[j];
                if (th < tf || (th == tf && j < jf)) { tf = th; jf = j; }
              }
            }
          } else if (it < SC) {
            const int32_t j = (int32_t)(it - S);
            const double t = capsule_t(ox, oy, oz, dx, dy, dz, cp0 + 3 * j, cp1 + 3 * j, cr[j]);
            if (t < tc || (t == tc && t < INF && j < jc)) { tc = t; jc = j; }
          } else {
            const int32_t j = (int32_t)(it - SC);
            const double t = box_t(ox, oy, oz, dx, dy, dz, blo + 3 * j, bhi + 3 * j);
            if (t < tb || (t == tb && t < INF && j < jb)) { tb = t; jb = j; }
          }
        }
        limit = std::min(limit, std::min(tf, std::min(tc, tb)));
        if (dda_exit(s) >= limit) break;
        if (!dda_step(s, gs)) break;
      }
    }
    if (gf.n_items > 0 && dda_init(oi, di, gf, t0g, s) && t0g <= limit) {
      for (;;) {
        const int64_t cell = cell_of(s, gf);
        for (int64_t p = gf.start[cell]; p < gf.start[cell + 1]; ++p) {
          const int32_t j = gf.items[p];
          const double t = solid_sphere_t(ox, oy, oz, dx, dy, dz, fp[3 * j], fp[3 * j + 1],
                                          fp[3 * j + 2], fr[j]);
          if (t < tr || (t == tr && t < INF && j < jr)) { tr = t; jr = j; }
        }
        limit = std::min(limit, tr);
        if (dda_exit(s) >= limit) break;
        if (!dda_step(s, gf)) break;
      }
    }
    double best = INF;
    int8_t bk = 0;
    int32_t bi = -1;
    if (tg < best) { best = tg; bk = 1; bi = -1; }
    if (tf < best) { best = tf; bk = 2; bi = jf; }
    if (tc < best) { best = tc; bk = 3; bi = jc; }
    if (tb < best) { best = tb; bk = 4; bi = jb; }
    if (tr < best) { best = tr; bk = 5; bi = jr; }
    if (best > mri) continue;
    out_d[i] = best; out_k[i] = bk; out_i[i] = bi;
  }
  return 0;
}

}  // extern "C"
