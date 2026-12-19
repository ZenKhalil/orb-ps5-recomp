/*
 * orbitals-ps5-recomp — PS5 platform contracts, memory/stack constants, and hooks.
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#ifndef ORBITALS_PLAT_PS5_H
#define ORBITALS_PLAT_PS5_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
static_assert(sizeof(wchar_t) == 2, "PS5 x86_64-sie-ps5 ABI requires 16-bit wchar_t");
#else
_Static_assert(sizeof(wchar_t) == 2, "PS5 x86_64-sie-ps5 ABI requires 16-bit wchar_t");
#endif

#define ORBITALS_PS5_TITLE_ID "PPSA99201"
#define ORBITALS_PS5_PARAM_ATTR3 0x140040u
#define ORBITALS_PS5_HAS_SWAP 0

#define ORBITALS_PS5_MEM_FLOOR_MB 220u
#define ORBITALS_PS5_DMEM_TOTAL_MB 12016u
#define ORBITALS_PS5_FMEM_TOTAL_MB 720u
#define ORBITALS_PS5_FMEM_BUDGET_MB 450u

#define ORBITALS_PS5_PAGE_SIZE 0x4000u
#define ORBITALS_PS5_DIRECT_UNIT 0x10000u
#define ORBITALS_PS5_CODE_BASE 0x40000000ULL
#define ORBITALS_PS5_GUEST_VA_LIMIT (1ULL << 39)
#define ORBITALS_PS5_HOST_STACK_B (2u << 20)
#define ORBITALS_PS5_GUEST_STACK_B (4u << 20)
#define ORBITALS_PS5_MIN_STACK_B (256u << 10)

#define ORBITALS_PS5_DATA_ROOT "/data/orbitals-ps5"
#define ORBITALS_PS5_SAVES_ROOT "/data/orbitals-ps5/saves"
#define ORBITALS_PS5_LOGS_DIR "/data/orbitals-ps5/logs"
#define ORBITALS_PS5_KLOG_PATH "/data/orbitals-ps5/logs/orbitals_ps5.log"
#define ORBITALS_PS5_SNAP_PATH "/data/orbitals-ps5/logs/snap.png"
#define ORBITALS_PS5_EXIT_FLAG "/data/orbitals-ps5/exit.flag"
#define ORBITALS_PS5_SNAP_FLAG "/data/orbitals-ps5/snap.flag"
#define ORBITALS_PS5_INPUT_CMD "/data/orbitals-ps5/cmd_input.txt"

typedef struct OrbitalsPs5Arena {
    uint64_t dmem_total_bytes;
    uint64_t dmem_free_bytes;
    uint64_t dmem_largest_bytes;
    uint64_t fmem_free_bytes;
    uint32_t free_ranges;
    uint32_t floor_mb;
    int floor_ok;
} OrbitalsPs5Arena;

typedef struct OrbitalsPs5HeapInfo {
    uint64_t mapped_bytes;
    uint64_t peak_bytes;
    uint64_t in_use_bytes;
    uint64_t libc_fallbacks;
    uint32_t arenas;
    uint32_t segments;
} OrbitalsPs5HeapInfo;

int orbitals_mem_query_arena(OrbitalsPs5Arena *out);
int orbitals_mem_avail_floor_ok(const OrbitalsPs5Arena *arena);
int orbitals_mem_query_heap(OrbitalsPs5HeapInfo *out);

void orbitals_ps5_klog(const char *msg);
void orbitals_ps5_klog_signal_safe(const char *msg);
int orbitals_ps5_user_save_dir(char *out, size_t cap);
void orbitals_ps5_watchdog_start(void);
void orbitals_ps5_watchdog_note_frame(uint64_t frame_count);

/* PS5 Virtual Memory & Fault Manager (orbitals_vm_ps5.c) */
int orbitals_vm_reserve_identity(uint64_t base, uint64_t size);
void *orbitals_vm_reserve_any(uint64_t size);
int orbitals_vm_commit(void *addr, uint64_t size);
int orbitals_vm_decommit(void *addr, uint64_t size);
int orbitals_vm_protect(void *addr, uint64_t size, int prot_flags); /* 0=NONE, 1=RO, 2=RW */
int orbitals_vm_is_committed_range(uint64_t addr, uint64_t size);
int orbitals_vm_back_range(uint64_t addr, uint64_t size, int require_rw);
/* Query state at addr: returns 0=FREE, 1=RESERVED(NOACCESS), 2=COMMITTED(RO), 3=COMMITTED(RW) */
int orbitals_vm_query_state(uint64_t addr, uint64_t *region_base, uint64_t *region_size);
void orbitals_vm_register_nvn_fault_cb(int (*cb)(void *addr, int is_write, void *ucv));
void orbitals_vm_register_nvn_guard_cb(int (*cb)(void));
void orbitals_vm_install_fault_handlers(void);

/* PS5 AudioOut 240<->256 ring backend (orbitals_audio_ps5.c) */
enum { ORB_AUDIO_GRAIN = 256u };
/* Zero opts in to repairing the missing end of one partial device read. */
enum { ORB_AUDIO_BRIDGE = 0u, ORB_AUDIO_SAFETY = 65535u };
int orbitals_audio_ps5_open(void);
void orbitals_audio_ps5_close(void);
int orbitals_audio_ps5_write_s16(const int16_t *stereo_s16, uint32_t frames);
int orbitals_audio_ps5_write_bridge(const int16_t *stereo_s16, uint32_t frames);
int orbitals_audio_ps5_defer(uint32_t minimum);
int orbitals_audio_ps5_pad(uint32_t frames);
int orbitals_audio_ps5_reclaim(uint32_t frames);
uint32_t orbitals_audio_ps5_queued_bytes(void);
uint32_t orbitals_audio_ps5_pcm_frames(void);
uint64_t orbitals_audio_ps5_requested_frames(void);

#ifdef __cplusplus
}
#endif

#endif /* ORBITALS_PLAT_PS5_H */
