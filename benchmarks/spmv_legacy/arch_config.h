// arch_config.h — Compile-time hardware pre-settings for EHYB
// Target: NVIDIA RTX 6000 Ada Generation (Ada Lovelace, sm_89)
//
// Change PRESET_SM_COUNT and PRESET_SHARED_MEM_PER_SM when targeting a
// different GPU architecture, then recompile.
// gpu_detect.cu validates these against the actual runtime GPU and prints a
// warning if they don't match — it does NOT override them at runtime.

#ifndef ARCH_CONFIG_H
#define ARCH_CONFIG_H

// Number of SMs on the target GPU.
// H100 SXM / GH200 : 132
// A100 SXM4 80GB   : 108
// RTX 6000 Ada     : 142
#ifndef PRESET_SM_COUNT
#define PRESET_SM_COUNT          142
#endif

// Maximum configurable shared memory per SM (bytes).
// H100 / GH200     : 228 * 1024
// A100             : 164 * 1024
// RTX 6000 Ada     : 100 * 1024
#ifndef PRESET_SHARED_MEM_PER_SM
#define PRESET_SHARED_MEM_PER_SM (100 * 1024)
#endif

#endif // ARCH_CONFIG_H
