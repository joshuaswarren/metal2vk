// m2v-run: run one compute entry point from a SPIR-V file on one Vulkan device.
// usage: m2v-run SPV ENTRY GX GY GZ [--iters N] [--warmup N] [--local X Y Z] [--push FILE] [--buf FILE]... [--dump IDX:FILE]...
//                [--no-timestamps] [--timeout-ms N] [--validation]
// Buffers are bound to set 0, bindings 0..n-1 in the order given (storage buffers); the run fails (exit 8) unless the
// entry's own bindings are exactly 0..n-1, and --local fails unless the module takes its workgroup size from spec
// constants 0, 1, 2. Every feature the device offers is enabled, as before; each SPIR-V capability the module
// declares must map to a feature the device has (reported as required_features), else exit 5.
// One submit records N back-to-back dispatches, each followed by a compute-to-compute memory barrier, then a
// compute-to-host barrier for --dump; N = 0 records an empty command buffer (no binds, barriers or timestamps).
// --warmup submits it N more times first, untimed. wall_us is host time from vkQueueSubmit to the
// fence wait returning. With timestamps (the default) the legacy stdout line also reports GPU time from two queries
// around the dispatches; --no-timestamps records none. --validation enables VK_LAYER_KHRONOS_validation and counts
// its error and warning messages (exit 5 if the layer is absent or fails to load). Validation messages never change
// the exit code: the counts are in the JSON line, and the caller decides.
// Exit codes: 0 ok, 1 usage, 2 a Vulkan call failed, 3 file I/O, 4 no host-visible coherent memory type the buffer
// allows, 5 unsupported, 6 fence timeout (--timeout-ms, default and maximum 15000), 7 VK_ERROR_DEVICE_LOST,
// 8 the arguments disagree with the module. The last stdout line is always one JSON object with the same keys
// (m2v_run, status, exit, detail, entry, device, float_controls, required_features, validation, timing, inject,
// libraries). On a timeout or a lost device the runner exits without freeing anything: the work may still be in
// flight, and the kernel driver reclaims the process's resources. M2V_RUN_INJECT=timeout|device_lost|hang replaces
// the result of the final, already completed fence wait (hang: sleep on the CPU) so a supervisor's handling can be
// tested without hanging the GPU.
// Build: cc -O2 m2v-run.c -lvulkan -o m2v-run
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

// Most storage buffers one dispatch can bind (the fused oMLX kernels take 17 and more).
#define M2V_MAX_BUFS 64
#define M2V_MAX_TIMEOUT_MS 15000u

// Everything the final JSON line reports; filled in as the run gets that far, so an early failure still prints it.
static struct {
  const char* entry; const char* inject; int validation, timestamps, iters, warmup;
  VkPhysicalDeviceProperties2* pr; VkPhysicalDeviceVulkan12Properties* p12;
  char features[1024]; unsigned verrors, vwarnings; double wall_us, gpu_us;
} R = { .wall_us = -1, .gpu_us = -1 };

static void jstr(const char* s) {  // a JSON string literal
  putchar('"');
  for (; s && *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') printf("\\%c", c); else if (c < 0x20) printf("\\u%04x", c); else putchar(c);
  }
  putchar('"');
}

static void jnum(double v) { if (v < 0) printf("null"); else printf("%.1f", v); }

// Loaded Vulkan loader, ICD and layer libraries, from the process's own memory map (Linux; [] elsewhere).
static void libraries(void) {
  char seen[16][512]; int n = 0; char line[1024]; FILE* f = fopen("/proc/self/maps", "r");
  putchar('[');
  while (f && fgets(line, sizeof line, f)) {
    char* p = strchr(line, '/'); if (!p || (!strstr(p, "vulkan") && !strstr(p, "VkLayer"))) continue;
    p[strcspn(p, "\n")] = 0; int dup = 0;
    for (int i = 0; i < n; i++) dup |= !strcmp(seen[i], p);
    if (dup || n == 16) continue;
    snprintf(seen[n], sizeof seen[n], "%s", p); if (n) putchar(','); jstr(seen[n++]);
  }
  if (f) fclose(f);
  putchar(']');
}

static int layer_loaded(void) {
  char line[1024]; int hit = 0; FILE* f = fopen("/proc/self/maps", "r");
  while (f && fgets(line, sizeof line, f)) hit |= strstr(line, "VkLayer_khronos_validation") != NULL;
  if (f) fclose(f);
  return hit;
}

static const char* dev_type(VkPhysicalDeviceType t) {
  return t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated_gpu" : t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete_gpu"
       : t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? "virtual_gpu" : t == VK_PHYSICAL_DEVICE_TYPE_CPU ? "cpu" : "other";
}

// Print the result line and exit. A timeout or lost device skips every destructor (_exit): see the header.
static void finish(const char* status, int code, const char* detail) {
  printf("{\"m2v_run\":1,\"status\":"); jstr(status); printf(",\"exit\":%d,\"detail\":", code); jstr(detail);
  printf(",\"entry\":"); jstr(R.entry);
  if (R.p12) {
    VkPhysicalDeviceProperties* p = &R.pr->properties; VkPhysicalDeviceVulkan12Properties* q = R.p12;
    printf(",\"device\":{\"name\":"); jstr(p->deviceName);
    printf(",\"type\":\"%s\",\"vendor_id\":%u,\"device_id\":%u,\"api_version\":\"%u.%u.%u\",\"driver_version\":%u,"
           "\"driver_id\":%d,\"driver_name\":", dev_type(p->deviceType), p->vendorID, p->deviceID,
           VK_API_VERSION_MAJOR(p->apiVersion), VK_API_VERSION_MINOR(p->apiVersion), VK_API_VERSION_PATCH(p->apiVersion),
           p->driverVersion, (int)q->driverID);
    jstr(q->driverName); printf(",\"driver_info\":"); jstr(q->driverInfo);
    printf("},\"float_controls\":{\"denorm_independence\":%d,\"rounding_independence\":%d,"
           "\"denorm_preserve_f16\":%u,\"denorm_preserve_f32\":%u,\"denorm_flush_f16\":%u,\"denorm_flush_f32\":%u,"
           "\"rte_f16\":%u,\"rte_f32\":%u,\"rtz_f16\":%u,\"rtz_f32\":%u,\"signed_zero_inf_nan_f16\":%u,\"signed_zero_inf_nan_f32\":%u}",
           (int)q->denormBehaviorIndependence, (int)q->roundingModeIndependence, q->shaderDenormPreserveFloat16,
           q->shaderDenormPreserveFloat32, q->shaderDenormFlushToZeroFloat16, q->shaderDenormFlushToZeroFloat32,
           q->shaderRoundingModeRTEFloat16, q->shaderRoundingModeRTEFloat32, q->shaderRoundingModeRTZFloat16,
           q->shaderRoundingModeRTZFloat32, q->shaderSignedZeroInfNanPreserveFloat16, q->shaderSignedZeroInfNanPreserveFloat32);
  } else printf(",\"device\":null,\"float_controls\":null");
  printf(",\"required_features\":[%s],\"validation\":{\"requested\":%s,\"layer_loaded\":%s,\"errors\":%u,\"warnings\":%u}",
         R.features, R.validation ? "true" : "false", layer_loaded() ? "true" : "false", R.verrors, R.vwarnings);
  printf(",\"timing\":{\"timestamps\":%s,\"iters\":%d,\"warmup\":%d,\"wall_us\":", R.timestamps ? "true" : "false", R.iters, R.warmup);
  jnum(R.wall_us); printf(",\"gpu_us\":"); jnum(R.gpu_us); printf("},\"inject\":"); if (R.inject) jstr(R.inject); else printf("null");
  printf(",\"libraries\":"); libraries(); printf("}\n");
  fflush(stdout); fflush(stderr);
  if (code == 6 || code == 7) _exit(code);
  exit(code);
}

__attribute__((format(printf, 3, 4))) static void failf(const char* status, int code, const char* fmt, ...) {
  char d[512]; va_list ap; va_start(ap, fmt); vsnprintf(d, sizeof d, fmt, ap); va_end(ap);
  fprintf(stderr, "m2v-run: %s\n", d); finish(status, code, d);
}

static long long num(const char* what, const char* s, long long lo, long long hi) {  // a whole decimal in lo..hi, or a usage error
  char* end; errno = 0; long long v = strtoll(s, &end, 10);
  if (!*s || *end || errno || v < lo || v > hi) failf("error", 1, "%s wants an integer in %lld..%lld, got '%s'", what, lo, hi, s);
  return v;
}

static void vkfail(VkResult r, const char* what, int line) {
  char d[512]; snprintf(d, sizeof d, "%s failed: %d (line %d)", what, r, line); fprintf(stderr, "%s\n", d);
  finish(r == VK_ERROR_DEVICE_LOST ? "device_lost" : "error", r == VK_ERROR_DEVICE_LOST ? 7 : 2, d);
}
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) vkfail(r_, #x, __LINE__); } while (0)

static void* readf(const char* p, size_t* n) {  // the whole file; pipes too, where ftell has no answer
  FILE* f = fopen(p, "rb"); if (!f) { perror(p); failf("error", 3, "cannot read %s", p); }
  size_t cap = 1 << 16; char* b = malloc(cap); *n = 0;
  for (size_t r; b && (r = fread(b + *n, 1, cap - *n, f)) > 0;)
    if ((*n += r) == cap) b = realloc(b, cap *= 2);
  if (!b || ferror(f)) failf("error", 3, "cannot read %s", p);
  fclose(f); return b;
}

// SPIR-V capability -> device feature: 0 core, 1/2/3 Vulkan 1.1/1.2/1.3, 4 cooperative matrix.
// One capability can need several rows (VariablePointers needs both). A capability not listed here is exit 5.
typedef struct { uint32_t cap; int which; size_t off; const char* name; } CapFeature;
#define CF(c, w, T, f) { c, w, offsetof(T, f), #f }
static const CapFeature CAPS[] = {
  CF(9, 2, VkPhysicalDeviceVulkan12Features, shaderFloat16), CF(10, 0, VkPhysicalDeviceFeatures, shaderFloat64),
  CF(11, 0, VkPhysicalDeviceFeatures, shaderInt64), CF(12, 2, VkPhysicalDeviceVulkan12Features, shaderBufferInt64Atomics),
  CF(22, 0, VkPhysicalDeviceFeatures, shaderInt16), CF(39, 2, VkPhysicalDeviceVulkan12Features, shaderInt8),
  CF(4433, 1, VkPhysicalDeviceVulkan11Features, storageBuffer16BitAccess),
  CF(4434, 1, VkPhysicalDeviceVulkan11Features, uniformAndStorageBuffer16BitAccess),
  CF(4435, 1, VkPhysicalDeviceVulkan11Features, storagePushConstant16),
  CF(4441, 1, VkPhysicalDeviceVulkan11Features, variablePointersStorageBuffer),
  CF(4442, 1, VkPhysicalDeviceVulkan11Features, variablePointersStorageBuffer), CF(4442, 1, VkPhysicalDeviceVulkan11Features, variablePointers),
  CF(4448, 2, VkPhysicalDeviceVulkan12Features, storageBuffer8BitAccess),
  CF(4449, 2, VkPhysicalDeviceVulkan12Features, uniformAndStorageBuffer8BitAccess),
  CF(4450, 2, VkPhysicalDeviceVulkan12Features, storagePushConstant8),
  CF(5345, 2, VkPhysicalDeviceVulkan12Features, vulkanMemoryModel),
  CF(5346, 2, VkPhysicalDeviceVulkan12Features, vulkanMemoryModel), CF(5346, 2, VkPhysicalDeviceVulkan12Features, vulkanMemoryModelDeviceScope),
  CF(5347, 2, VkPhysicalDeviceVulkan12Features, bufferDeviceAddress),
  CF(6018, 3, VkPhysicalDeviceVulkan13Features, shaderIntegerDotProduct),  // DotProductInput4x8BitPacked
  CF(6019, 3, VkPhysicalDeviceVulkan13Features, shaderIntegerDotProduct),  // DotProduct
  CF(6022, 4, VkPhysicalDeviceCooperativeMatrixFeaturesKHR, cooperativeMatrix),
};
// GroupNonUniform (61) .. GroupNonUniformQuad (68) need a subgroup operation bit, not a feature.
static const VkSubgroupFeatureFlags SUBGROUP_OPS[8] = { VK_SUBGROUP_FEATURE_BASIC_BIT, VK_SUBGROUP_FEATURE_VOTE_BIT,
  VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, VK_SUBGROUP_FEATURE_BALLOT_BIT, VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
  VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, VK_SUBGROUP_FEATURE_CLUSTERED_BIT, VK_SUBGROUP_FEATURE_QUAD_BIT };

// What the module itself says: its capabilities, and for ENTRY the descriptor bindings in set 0 it uses and
// whether spec constants 0, 1, 2 exist (clspv's workgroup size). SPIR-V 1.4+ lists every global an entry uses
// in its OpEntryPoint interface; for older modules the bindings are those of the whole module.
typedef struct { uint32_t caps[64]; int ncaps; int nbind, bind_ok, spec_ok, found; } Module;
typedef struct { uint32_t id, val; } Dec;
static int dec_cmp(const void* a, const void* b) { uint32_t x = ((const Dec*)a)->id, y = ((const Dec*)b)->id; return (x > y) - (x < y); }
static Module scan(const uint32_t* w, size_t nw, const char* entry) {
  Module m = { .bind_ok = 1 }; uint32_t spec = 0;
  static uint32_t iface[4096]; size_t ni = 0;
  if (nw < 5 || w[0] != 0x07230203u) failf("error", 8, "not a SPIR-V module");
  // An OpDecorate takes at least 4 words, so nw / 4 bounds both lists; the header's id bound is untrusted.
  Dec* binding = malloc((nw / 4 + 1) * sizeof *binding); Dec* set = malloc((nw / 4 + 1) * sizeof *set); size_t nbd = 0, nsd = 0;
  for (size_t i = 5; i < nw;) {
    uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
    if (n == 0 || i + n > nw) failf("error", 8, "malformed SPIR-V instruction at word %zu", i);
    if (op == 17 && m.ncaps < 64) m.caps[m.ncaps++] = w[i + 1];
    if (op == 71 && n >= 4) {
      if (w[i + 2] == 1 && w[i + 3] < 3) spec |= 1u << w[i + 3];          // SpecId
      if (w[i + 2] == 33) binding[nbd++] = (Dec){ w[i + 1], w[i + 3] };   // Binding
      if (w[i + 2] == 34) set[nsd++] = (Dec){ w[i + 1], w[i + 3] };       // DescriptorSet
    }
    if (op == 15 && n > 3 && !strncmp((const char*)&w[i + 3], entry, (n - 3) * 4) && strlen(entry) < (n - 3) * 4) {
      size_t k = 3 + strlen(entry) / 4 + 1;                              // words of the name, NUL included
      m.found = 1;
      for (; k < n && ni < 4096; k++) iface[ni++] = w[i + k];
    }
    i += n;
  }
  m.spec_ok = spec == 7u;
  uint64_t used = 0; int all = (w[1] < 0x00010400u);
  qsort(set, nsd, sizeof *set, dec_cmp);
  for (size_t b = 0; b < nbd; b++) {
    uint32_t id = binding[b].id; Dec key = { id, 0 };
    const Dec* s = bsearch(&key, set, nsd, sizeof *set, dec_cmp);
    if (s && s->val != 0) continue;
    int in = all;
    for (size_t k = 0; !in && k < ni; k++) in = iface[k] == id;
    if (in) { if (binding[b].val >= 64) m.bind_ok = 0; else used |= 1ull << binding[b].val; }
  }
  while (m.nbind < 64 && (used >> m.nbind) & 1) m.nbind++;
  if (used != (m.nbind == 64 ? ~0ull : (1ull << m.nbind) - 1)) m.bind_ok = 0;  // a gap: not 0..n-1
  free(binding); free(set);
  return m;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
                                                 const VkDebugUtilsMessengerCallbackDataEXT* d, void* user) {
  (void)type; (void)user;
  if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) R.verrors++;
  else if (sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) R.vwarnings++;
  else return VK_FALSE;
  fprintf(stderr, "validation: %s\n", d->pMessage);
  return VK_FALSE;
}

static void wait(VkDevice dev, VkFence fence, uint64_t timeout_ms, int last) {
  VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, timeout_ms * 1000000ull);
  if (r == VK_SUCCESS && last && R.inject) {  // the GPU has finished; only the reported outcome changes
    if (!strcmp(R.inject, "timeout")) r = VK_TIMEOUT;
    else if (!strcmp(R.inject, "device_lost")) r = VK_ERROR_DEVICE_LOST;
    else for (;;) sleep(60);  // hang: idle on the CPU until the supervisor kills the process
  }
  if (r == VK_TIMEOUT) failf("timeout", 6, "fence not signaled within %llu ms", (unsigned long long)timeout_ms);
  if (r != VK_SUCCESS) vkfail(r, "vkWaitForFences", __LINE__);
}

int main(int argc, char** argv) {
  const char* usage = "usage: m2v-run SPV ENTRY GX GY GZ [--iters N] [--warmup N] [--local X Y Z] [--push F] [--buf F]... "
                      "[--dump I:F]... [--no-timestamps] [--timeout-ms N] [--validation]";
  if (argc < 6) { fprintf(stderr, "%s\n", usage); return 1; }
  const char* spv = argv[1]; const char* entry = argv[2]; R.entry = entry; R.timestamps = 1; R.iters = 1;
  uint32_t g[3] = { num("GX", argv[3], 0, UINT32_MAX), num("GY", argv[4], 0, UINT32_MAX), num("GZ", argv[5], 0, UINT32_MAX) };
  uint32_t local[3] = {0, 0, 0}; uint64_t timeout_ms = M2V_MAX_TIMEOUT_MS;
  const char* pushf = NULL; const char* bufs[M2V_MAX_BUFS]; int nb = 0; const char* dumps[M2V_MAX_BUFS]; int didx[M2V_MAX_BUFS], nd = 0;
  for (int i = 6; i < argc; i++) {
    const char* a = argv[i]; const char* one = " --iters --warmup --push --buf --dump --timeout-ms ";
    char key[64]; snprintf(key, sizeof key, " %s ", a);
    int need = !strcmp(a, "--local") ? 3 : (!strcmp(a, "--no-timestamps") || !strcmp(a, "--validation")) ? 0 : strstr(one, key) ? 1 : -1;
    if (need < 0) failf("error", 1, "unknown option %s; %s", a, usage);
    if (i + need >= argc) failf("error", 1, "%s needs %d value(s)", a, need);
    if (!strcmp(a, "--iters")) R.iters = num(a, argv[++i], 0, INT_MAX);
    else if (!strcmp(a, "--warmup")) R.warmup = num(a, argv[++i], 0, INT_MAX);
    else if (!strcmp(a, "--local")) for (int k = 0; k < 3; k++) local[k] = num(a, argv[++i], 1, UINT32_MAX);
    else if (!strcmp(a, "--push")) pushf = argv[++i];
    else if (!strcmp(a, "--buf")) { if (nb >= M2V_MAX_BUFS) failf("error", 1, "more than %d --buf", M2V_MAX_BUFS); bufs[nb++] = argv[++i]; }
    else if (!strcmp(a, "--dump")) { if (nd >= M2V_MAX_BUFS) failf("error", 1, "more than %d --dump", M2V_MAX_BUFS); dumps[nd++] = argv[++i]; }
    else if (!strcmp(a, "--no-timestamps")) R.timestamps = 0;
    else if (!strcmp(a, "--validation")) R.validation = 1;
    else if (!strcmp(a, "--timeout-ms")) timeout_ms = num(a, argv[++i], 1, M2V_MAX_TIMEOUT_MS);
  }
  if (!R.iters) R.timestamps = 0;  // an empty submit records nothing, timestamps included
  for (int i = 0; i < nd; i++) {
    char* end; errno = 0; long long v = strtoll(dumps[i], &end, 10);
    if (end == dumps[i] || *end != ':' || errno || v < 0 || v >= nb) failf("error", 1, "--dump %s: want IDX:FILE with IDX below %d", dumps[i], nb);
    didx[i] = (int)v;
  }
  R.inject = getenv("M2V_RUN_INJECT");
  if (R.inject && strcmp(R.inject, "timeout") && strcmp(R.inject, "device_lost") && strcmp(R.inject, "hang"))
    failf("error", 1, "M2V_RUN_INJECT=%s; choose timeout, device_lost or hang", R.inject);
  size_t cn; uint32_t* code = readf(spv, &cn);
  Module mod = scan(code, cn / 4, entry);
  if (!mod.found) failf("error", 8, "%s has no entry point named %s", spv, entry);
  if (!mod.bind_ok || mod.nbind != nb)
    failf("error", 8, "%d --buf given, but entry %s uses set-0 bindings %s%d (check the reflection)", nb, entry,
          mod.bind_ok ? "0.." : "with a gap, below ", mod.nbind - 1);
  if (local[0] && !mod.spec_ok) failf("error", 8, "--local given, but %s has no workgroup-size spec constants 0, 1, 2", spv);

  const char* layer = "VK_LAYER_KHRONOS_validation"; const char* iexts[1] = { VK_EXT_DEBUG_UTILS_EXTENSION_NAME };
  if (R.validation) {
    uint32_t nl = 0; vkEnumerateInstanceLayerProperties(&nl, 0);
    VkLayerProperties lp[64]; if (nl > 64) nl = 64; vkEnumerateInstanceLayerProperties(&nl, lp); int have = 0;
    for (uint32_t i = 0; i < nl; i++) have |= !strcmp(lp[i].layerName, layer);
    if (!have) failf("unsupported", 5, "--validation: %s not found (put its manifest directory in VK_LAYER_PATH)", layer);
  }
  VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "m2v", 1, "m2v", 1, VK_API_VERSION_1_3 };
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai, R.validation ? 1u : 0u, R.validation ? &layer : 0,
                               R.validation ? 1u : 0u, R.validation ? iexts : 0 };
  VkInstance inst; VkResult ir = vkCreateInstance(&ici, 0, &inst);
  if (ir == VK_ERROR_LAYER_NOT_PRESENT)  // the manifest was found but its library did not load
    failf("unsupported", 5, "--validation: %s did not load (put its library directory in LD_LIBRARY_PATH; VK_LOADER_DEBUG=error says why)", layer);
  if (ir != VK_SUCCESS) vkfail(ir, "vkCreateInstance", __LINE__);
  if (R.validation) {
    VkDebugUtilsMessengerCreateInfoEXT mi = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, 0, 0,
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
      VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
      on_message, 0 };
    PFN_vkCreateDebugUtilsMessengerEXT mk = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT");
    VkDebugUtilsMessengerEXT msg; if (!mk) failf("unsupported", 5, "--validation: %s missing", iexts[0]);
    CK(mk(inst, &mi, 0, &msg));
  }
  uint32_t nph = 0; vkEnumeratePhysicalDevices(inst, &nph, 0);
  VkPhysicalDevice phs[8]; if (nph > 8) nph = 8; vkEnumeratePhysicalDevices(inst, &nph, phs);
  int want = getenv("M2V_DEV") ? num("M2V_DEV", getenv("M2V_DEV"), 0, INT_MAX) : 0;
  if ((uint32_t)want >= nph) failf("unsupported", 5, "M2V_DEV=%d, but the loader reports %u device(s)", want, nph);
  VkPhysicalDevice ph = phs[want];
  static VkPhysicalDeviceVulkan12Properties p12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
  static VkPhysicalDeviceVulkan11Properties p11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p12 };
  static VkPhysicalDeviceProperties2 pr = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11 };
  vkGetPhysicalDeviceProperties2(ph, &pr); R.pr = &pr; R.p12 = &p12;
  fprintf(stderr, "device: %s subgroup=%u ts_period_ns=%.3f\n", pr.properties.deviceName, p11.subgroupSize, pr.properties.limits.timestampPeriod);
  if (pr.properties.apiVersion < VK_API_VERSION_1_3) failf("unsupported", 5, "%s reports Vulkan below 1.3", pr.properties.deviceName);

  uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(ph, 0, &ne, 0);
  VkExtensionProperties* ep = malloc((ne ? ne : 1) * sizeof *ep); vkEnumerateDeviceExtensionProperties(ph, 0, &ne, ep);
  int have_cm = 0; for (uint32_t i = 0; i < ne; i++) have_cm |= !strcmp(ep[i].extensionName, "VK_KHR_cooperative_matrix");
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR hcm = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
  VkPhysicalDeviceVulkan13Features h13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, have_cm ? &hcm : 0 };
  VkPhysicalDeviceVulkan12Features h12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &h13 };
  VkPhysicalDeviceVulkan11Features h11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &h12 };
  VkPhysicalDeviceFeatures2 h2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &h11 };
  // enable everything the device offers (shaderFloat16, 16-bit storage, variable pointers ...): clspv does not
  // declare every capability its types need (8-bit StorageBuffer members without StorageBuffer8BitAccess), so the
  // declared capabilities are a floor to check, not the set to enable
  vkGetPhysicalDeviceFeatures2(ph, &h2);
  char* have_f[] = { (char*)&h2.features, (char*)&h11, (char*)&h12, (char*)&h13, (char*)&hcm }; size_t fl = 0;
  for (int c = 0; c < mod.ncaps; c++) {
    uint32_t cap = mod.caps[c]; int known = cap == 1;  // Shader: core
    if (cap >= 61 && cap <= 68) {
      known = 1;
      if (!(p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || !(p11.subgroupSupportedOperations & SUBGROUP_OPS[cap - 61]))
        failf("unsupported", 5, "module needs SPIR-V capability %u, a subgroup operation the device lacks in compute", cap);
    }
    for (size_t k = 0; k < sizeof CAPS / sizeof *CAPS; k++) {
      if (CAPS[k].cap != cap) continue;
      known = 1;
      VkBool32 have = *(VkBool32*)(have_f[CAPS[k].which] + CAPS[k].off);
      if (!have) failf("unsupported", 5, "module needs device feature %s (SPIR-V capability %u)", CAPS[k].name, cap);
      char q[64]; snprintf(q, sizeof q, "\"%s\"", CAPS[k].name);  // quoted: variablePointers is inside variablePointersStorageBuffer
      if (!strstr(R.features, q) && fl + strlen(q) + 2 < sizeof R.features) fl += sprintf(R.features + fl, "%s%s", fl ? "," : "", q);
    }
    if (!known) failf("unsupported", 5, "module declares SPIR-V capability %u, which m2v-run does not map to a device feature", cap);
  }
  float prio = 1.0f; VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &prio };
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(ph, &nq, 0);
  VkQueueFamilyProperties qp[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(ph, &nq, qp);
  int qf = -1; for (uint32_t i = 0; i < nq && qf < 0; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) qf = (int)i;
  if (qf < 0) failf("unsupported", 5, "no compute queue family");
  qi.queueFamilyIndex = (uint32_t)qf;
  if (R.timestamps && !qp[qf].timestampValidBits) failf("unsupported", 5, "the compute queue has no timestamps; pass --no-timestamps");
  const char* exts[1] = { "VK_KHR_cooperative_matrix" };
  fprintf(stderr, "cooperativeMatrix feature: %d\n", (int)hcm.cooperativeMatrix);
  if (!hcm.cooperativeMatrix) h13.pNext = 0;  // chain the struct only when its extension is enabled
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &h2, 0, 1, &qi, 0, 0, hcm.cooperativeMatrix ? 1u : 0u, hcm.cooperativeMatrix ? exts : 0 };
  VkDevice dev; CK(vkCreateDevice(ph, &dci, 0, &dev));
  VkQueue q; vkGetDeviceQueue(dev, qi.queueFamilyIndex, 0, &q);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(ph, &mp);
  VkBuffer buf[M2V_MAX_BUFS]; VkDeviceMemory mem[M2V_MAX_BUFS]; void* map[M2V_MAX_BUFS]; size_t sz[M2V_MAX_BUFS];
  for (int i = 0; i < nb; i++) {
    void* d = readf(bufs[i], &sz[i]);
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz[i] ? sz[i] : 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    CK(vkCreateBuffer(dev, &bi, 0, &buf[i]));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf[i], &mr);
    const VkMemoryPropertyFlags want_f = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mt = ~0u;  // first type this buffer allows (memoryTypeBits) that the host can map coherently
    for (uint32_t t = 0; t < mp.memoryTypeCount && mt == ~0u; t++)
      if ((mr.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want_f) == want_f) mt = t;
    if (mt == ~0u) failf("unsupported", 4, "no host-visible coherent memory type allowed for %s (memoryTypeBits 0x%x)", bufs[i], mr.memoryTypeBits);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, mt };
    CK(vkAllocateMemory(dev, &mai, 0, &mem[i])); CK(vkBindBufferMemory(dev, buf[i], mem[i], 0));
    CK(vkMapMemory(dev, mem[i], 0, VK_WHOLE_SIZE, 0, &map[i])); memcpy(map[i], d, sz[i]); free(d);
  }
  size_t pn = 0; void* pd = pushf ? readf(pushf, &pn) : NULL;
  VkDescriptorSetLayoutBinding lb[M2V_MAX_BUFS]; for (int i = 0; i < nb; i++) lb[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0 };
  VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, nb, lb };
  VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dl));
  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)pn };
  VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dl, pn ? 1 : 0, pn ? &pcr : 0 };
  VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
  VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, cn, code };
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, 0, &sm));
  // clspv emits the workgroup size as spec constants 0..2 (default 1,1,1); the real size is in its reflection.
  VkSpecializationMapEntry sme[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } };
  VkSpecializationInfo spi = { 3, sme, sizeof local, local };
  VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, local[0] ? &spi : 0 }, pl };
  VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &cpi, 0, &pipe));
  VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nb ? nb : 1 };
  VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps };
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dl };
  VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
  VkDescriptorBufferInfo bin[M2V_MAX_BUFS]; VkWriteDescriptorSet wr[M2V_MAX_BUFS];
  for (int i = 0; i < nb; i++) { bin[i] = (VkDescriptorBufferInfo){ buf[i], 0, VK_WHOLE_SIZE };
    wr[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bin[i] }; }
  vkUpdateDescriptorSets(dev, nb, wr, 0, 0);
  VkQueryPool qpool = VK_NULL_HANDLE;
  if (R.timestamps) { VkQueryPoolCreateInfo qpi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2 }; CK(vkCreateQueryPool(dev, &qpi, 0, &qpool)); }
  VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qi.queueFamilyIndex };
  VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, 0, &cp));
  VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbi, &cb));
  VkCommandBufferBeginInfo bi2 = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  CK(vkBeginCommandBuffer(cb, &bi2));
  if (R.iters) {  // --iters 0: an empty command buffer, no binds and no barriers
    if (R.timestamps) vkCmdResetQueryPool(cb, qpool, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
    if (pn) vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)pn, pd);
    if (R.timestamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    for (int it = 0; it < R.iters; it++) {
      vkCmdDispatch(cb, g[0], g[1], g[2]);
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
    }
    if (R.timestamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    VkMemoryBarrier hb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };  // for --dump
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, 0, 0, 0);
  }
  CK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));
  VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb };
  for (int w = 0; w < R.warmup; w++) { CK(vkQueueSubmit(q, 1, &si, fence)); wait(dev, fence, timeout_ms, 0); CK(vkResetFences(dev, 1, &fence)); }
  struct timespec w0, w1; clock_gettime(CLOCK_MONOTONIC, &w0);
  CK(vkQueueSubmit(q, 1, &si, fence));
  wait(dev, fence, timeout_ms, 1);
  clock_gettime(CLOCK_MONOTONIC, &w1);
  R.wall_us = (w1.tv_sec - w0.tv_sec) * 1e6 + (w1.tv_nsec - w0.tv_nsec) / 1e3;
  if (R.timestamps) {
    uint64_t ts[2]; CK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double ns = (double)(ts[1] - ts[0]) * pr.properties.limits.timestampPeriod; R.gpu_us = ns / 1e3;
    printf("iters=%d total_us=%.1f per_dispatch_us=%.3f wall_us=%.1f\n", R.iters, ns / 1e3, ns / 1e3 / R.iters, R.wall_us);
  }
  for (int i = 0; i < nd; i++) {
    int idx = didx[i]; const char* fn = strchr(dumps[i], ':') + 1;
    FILE* f = fopen(fn, "wb"); if (!f || fwrite(map[idx], 1, sz[idx], f) != sz[idx]) failf("error", 3, "cannot write %s", fn);
    fclose(f);
  }
  finish("ok", 0, "");
}
