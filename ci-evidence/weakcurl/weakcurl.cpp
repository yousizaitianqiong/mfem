#include "mfem.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace mfem;
namespace
{
static_assert(std::is_same<real_t, double>::value, "FP64 MFEM required");
constexpr unsigned seed = 5702;
constexpr int check_n = 2;
constexpr double tolerance = 1e-11;
#if defined(MFEM_USE_CUDA)
constexpr const char *compiled_gpu = "cuda";
#elif defined(MFEM_USE_HIP)
constexpr const char *compiled_gpu = "hip";
#else
constexpr const char *compiled_gpu = "";
#endif

void require(bool ok, const char *message)
{
   if (!ok) { throw std::runtime_error(message); }
}

int positive(const std::string &s)
{
   int n = 0;
   const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
   require(r.ec == std::errc() && r.ptr == s.data() + s.size() && n > 0,
           "expected a positive integer");
   return n;
}

struct Case
{
   std::string backend, basis;
   int d, q, n = check_n, warmup = 0, calls = 0, samples = 0;
};

bool compare(const char *label, const Vector &got, const Vector &ref, int calls)
{
   require(got.Size() == ref.Size() && got.Size() > 0, "output shape mismatch");
   const double *a = got.HostRead(), *b = ref.HostRead();
   double err = 0.0, norm = 0.0, ref_norm = 0.0;
   int nonfinite = 0;
   for (int i = 0; i < got.Size(); ++i)
   {
      const double value = a[i] / calls;
      if (!std::isfinite(value) || !std::isfinite(b[i])) { ++nonfinite; continue; }
      err = std::max(err, std::abs(value - b[i]));
      norm = std::max(norm, std::abs(value));
      ref_norm = std::max(ref_norm, std::abs(b[i]));
   }
   const bool ok = nonfinite == 0 && norm > 0 && ref_norm > 0 && err <= tolerance;
   std::cout << label << " size=" << got.Size() << " nonfinite=" << nonfinite
             << " ref_linf=" << ref_norm << " got_linf=" << norm
             << " max_abs=" << err << " atol=" << tolerance
             << " status=" << (ok ? "PASS" : "FAIL") << '\n';
   return ok;
}

void sync_device(bool gpu)
{
   if (gpu) { MFEM_DEVICE_SYNC; }
}

bool run(const Case &c, int n, bool timing)
{
   const bool mixed = c.basis == "mixed", gpu = c.backend != "cpu";
   Mesh mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
   const int trial_basis = mixed ? BasisType::ClosedUniform : BasisType::GaussLobatto;
   ND_FECollection trial_fec(c.d - 1, 3, trial_basis, BasisType::GaussLegendre);
   ND_FECollection test_fec(c.d - 1, 3, BasisType::GaussLobatto,
                           BasisType::GaussLegendre);
   FiniteElementSpace trial(&mesh, &trial_fec), test(&mesh, &test_fec);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 2 * c.q - 2);
   const auto ordering = ElementDofOrdering::LEXICOGRAPHIC;
   const auto *rx = trial.GetElementRestriction(ordering);
   const auto *ry = test.GetElementRestriction(ordering);
   require(rx && ry, "missing lexicographic restriction");
   const int edofs = 3 * (c.d - 1) * c.d * c.d;
   const auto &trial_fe = dynamic_cast<const VectorTensorFiniteElement &>(
                             *trial.GetTypicalFE());
   const auto &test_fe = dynamic_cast<const VectorTensorFiniteElement &>(
                            *test.GetTypicalFE());
   const bool same = &trial_fe.GetBasis1D() == &test_fe.GetBasis1D() &&
                     &trial_fe.GetOpenBasis1D() == &test_fe.GetOpenBasis1D();
   require(same == !mixed, "unexpected trial/test basis identity");
   for (const auto *fe : {&trial_fe, &test_fe})
   {
      const auto &closed = fe->GetDofToQuad(ir, DofToQuad::TENSOR);
      const auto &open = fe->GetDofToQuadOpen(ir, DofToQuad::TENSOR);
      require(fe->GetDof() == edofs && closed.ndof == c.d && open.ndof == c.d - 1 &&
              closed.nqpt == c.q && open.nqpt == c.q &&
              ir.GetNPoints() == c.q * c.q * c.q,
              "unexpected ND tensor or quadrature dimensions");
   }
   require(rx->Width() == trial.GetVSize() && ry->Width() == test.GetVSize() &&
           rx->Height() == edofs * mesh.GetNE() && ry->Height() == rx->Height(),
           "unexpected L/E vector dimensions");
   std::cout << "SHAPE phase=" << (timing ? "time" : "check") << " n=" << n
             << " ne=" << mesh.GetNE() << " dofs_per_element=" << edofs
             << " trial_L=" << rx->Width() << " test_L=" << ry->Width()
             << " trial_E=" << rx->Height() << " test_E=" << ry->Height() << '\n';

   ConstantCoefficient one(1.0);
   MixedVectorWeakCurlIntegrator weakcurl(one);
   BilinearFormIntegrator &pa = weakcurl; // 经公共虚接口调用派生类的重载。
   pa.SetIntRule(&ir);
   pa.AssemblePA(trial, test);
   Vector x(rx->Width());
   double *host_x = x.HostWrite();
   std::mt19937 rng(seed);
   constexpr double scale = 2.0 / (double(std::mt19937::max()) + 1.0);
   for (int i = 0; i < x.Size(); ++i) { host_x[i] = scale * rng() - 1.0; }
   const auto mt = Device::GetDeviceMemoryType();
   Vector xe(rx->Height(), mt), ye(ry->Height(), mt);
   xe.UseDevice(true);
   ye.UseDevice(true);
   rx->Mult(x, xe);
   ye = 0.0;
   if (gpu)
   {
      require(Device::QueryMemoryType(xe.Read()) == MemoryType::DEVICE &&
              Device::QueryMemoryType(ye.ReadWrite()) == MemoryType::DEVICE,
              "expected device-resident E-vectors");
      std::cout << "MEMORY trial_E=device test_E=device\n";
   }
   pa.AddMultPA(xe, ye);
   if (!timing)
   {
      MixedBilinearForm fa(&trial, &test);
      auto *integrator = new MixedVectorWeakCurlIntegrator(one);
      integrator->SetIntRule(&ir);
      fa.AddDomainIntegrator(integrator);
      fa.Assemble();
      fa.Finalize();
      Vector reference(ry->Width()), gathered(ry->Width());
      fa.Mult(x, reference);
      ry->MultTranspose(ye, gathered);
      sync_device(gpu);
      return compare("FA_CHECK", gathered, reference, 1);
   }

   Vector once(ye.Size(), mt);
   once.UseDevice(true);
   once = ye;
   for (int i = 0; i < c.warmup; ++i) { pa.AddMultPA(xe, ye); }
   std::vector<long long> elapsed(c.samples);
   for (auto &ns : elapsed)
   {
      ye = 0.0;
      sync_device(gpu);
      const auto start = std::chrono::steady_clock::now();
      for (int j = 0; j < c.calls; ++j) { pa.AddMultPA(xe, ye); }
      sync_device(gpu);
      const auto interval = std::chrono::steady_clock::now() - start;
      ns = std::chrono::duration_cast<std::chrono::nanoseconds>(interval).count();
      require(ns > 0, "timer returned an empty interval");
   }
   if (!compare("REPEAT_CHECK", ye, once, c.calls)) { return false; }
   for (int i = 0; i < c.samples; ++i)
   {
      std::cout << "SAMPLE index=" << i << " batch_ns=" << elapsed[i]
                << " ns_per_apply=" << double(elapsed[i]) / c.calls << '\n';
   }
   return true;
}
} // namespace

int main(int argc, char **argv)
try
{
   const std::string usage = "weakcurl check cpu|cuda|hip matched|mixed D Q\n"
                             "weakcurl time  cpu|cuda|hip matched|mixed D Q N warmup calls samples";
   if (argc < 2) { throw std::runtime_error(usage); }
   const std::string mode(argv[1]);
   if (!((mode == "check" && argc == 6) || (mode == "time" && argc == 10)))
   { throw std::runtime_error(usage); }
   Case c{argv[2], argv[3], positive(argv[4]), positive(argv[5])};
   const bool gpu = c.backend != "cpu";
   require(!gpu || c.backend == "cuda" || c.backend == "hip", "expected cpu, cuda or hip");
   require(c.basis == "matched" || c.basis == "mixed", "expected matched or mixed");
   require(c.d >= 2 && c.d <= 5 && c.q >= c.d && c.q <= 6,
           "require 2 <= D <= 5 and D <= Q <= 6");
   require(c.backend != "hip" || c.q <= 5 || c.d == 5,
           "generic HIP kernel requires Q <= 5");
   require(c.basis != "mixed" || c.d >= 4, "distinct closed nodes require D >= 4");
   if (mode == "time")
   {
      c.n = positive(argv[6]);
      c.warmup = positive(argv[7]);
      c.calls = positive(argv[8]);
      c.samples = positive(argv[9]);
      require(c.samples >= 2, "need at least two samples");
      require(9.0 * c.q * c.q * c.q * c.n * c.n * c.n <=
              std::numeric_limits<int>::max(), "mesh exceeds MFEM int range");
   }
   const std::string config = GetConfigStr();
   require(config.find("MFEM_USE_DOUBLE\n") != std::string::npos,
           "FP64 linked MFEM required");
   const bool cuda = c.backend == "cuda";
   const char *gpu_flag = cuda ? "MFEM_USE_CUDA\n" : "MFEM_USE_HIP\n";
   require(!gpu || (c.backend == compiled_gpu && config.find(gpu_flag) != std::string::npos),
           "requested backend absent from MFEM headers or linked library");
   const auto mask = cuda ? Backend::CUDA : (gpu ? Backend::HIP : Backend::CPU);
   Device device(c.backend.c_str());
   const auto other = ~static_cast<unsigned long>(Backend::CPU | mask);
   require(Device::Allows(mask) && !Device::Allows(other),
           "effective MFEM backends differ from request");
   device.Print();
   const char *trial_basis = c.basis == "mixed" ? "closed_uniform" : "gauss_lobatto";
   std::cout << std::setprecision(17) << "CASE kind=" << (gpu ? "gpu" : "cpu_smoke")
             << " mode=" << mode << " backend=" << c.backend << " basis=" << c.basis
             << " trial_closed=" << trial_basis << " test_closed=gauss_lobatto"
             << " open=gauss_legendre D=" << c.d << " Q=" << c.q
             << " precision=double seed=" << seed << " warmup=" << c.warmup
             << " calls=" << c.calls << " samples=" << c.samples
             << " mfem_git=" << std::quoted(GetGitStr()) << '\n';
   if (gpu)
   {
      require(Device::IsAvailable() && 0 <= Device::GetId() &&
              Device::GetId() < Device::GetDeviceCount(), "no active GPU");
      const auto uuid = Device::GetUUID(Device::GetId());
      require(!uuid.empty(), "missing GPU UUID");
      std::cout << "GPU ordinal=" << Device::GetId() << " uuid=" << uuid
                << " compute_units=" << Device::NumMultiprocessors() << '\n';
   }
   if (!run(c, check_n, false)) { return 2; }
   return mode == "time" && !run(c, c.n, true) ? 2 : 0;
}
catch (const std::exception &e)
{
   std::cerr << e.what() << '\n';
   return 1;
}
