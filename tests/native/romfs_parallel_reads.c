#include <sys/resource.h>
#include "rt.h"
static FILE* test_open(const char* path, const char* mode);
#define plat_fopen test_open
#include "svc_fs.c"
#undef plat_fopen

enum { files = 300 };
static RFile assets[files];
static char paths[files][32];
static unsigned first, entered, resume;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;

static const char* cold_path;
static unsigned opens, block_at, fail_open;

static FILE* test_open(const char* path, const char* mode) {
    if (path == cold_path) {
        pthread_mutex_lock(&gate);
        int block = ++opens == block_at;
        if (block) {
            entered = 1;
            pthread_cond_signal(&ready);
            while (!resume) pthread_cond_wait(&ready, &gate);
        }
        pthread_mutex_unlock(&gate);
        if (block && fail_open) { errno = ENOENT; return NULL; }
    }
    return fopen(path, mode);
}

void pm_init(PMutex* m) { pthread_mutex_init(&m->l, NULL); }
void pm_lock(PMutex* m) { pthread_mutex_lock(&m->l); }
void pm_unlock(PMutex* m) { pthread_mutex_unlock(&m->l); }
void pc_init(PCond* c) { pthread_cond_init(&c->c, NULL); }
void pc_broadcast(PCond* c) { pthread_cond_broadcast(&c->c); }
int pc_wait(PCond* c, PMutex* m, i64 ns) { return pthread_cond_wait(&c->c, &m->l); }
char g_datadir[1024], g_exedir[1024];
int plat_is_dir(const char* path) { return 0; }
u64 plat_file_size(const char* path) { return 0; }
int plat_dir_open(PDir* dir, const char* path) { return -1; }
int plat_dir_next(PDir* dir) { return 0; }
void plat_dir_close(PDir* dir) {}
const char* orbitals_layout_overlay(void) { return NULL; }
void orbitals_layout_overlay_mounted(int mounted) {}
void plat_message(const char* text, int error, int wait) {}
void logf_(int level, const char* text, ...) {
    if (cold_path && !strncmp(text, "romfs: ", 7) && !block_at) {
        pthread_mutex_lock(&gate);
        entered = 1;
        pthread_cond_signal(&ready);
        while (!resume) pthread_cond_wait(&ready, &gate);
        pthread_mutex_unlock(&gate);
    }
}
u64 plat_ns(void) { return 0; }

int orbitals_vm_back_range(uint64_t addr, uint64_t size, int rw) {
    if (addr == (uintptr_t)&first) {
        pthread_mutex_lock(&gate);
        entered = 1;
        pthread_cond_signal(&ready);
        while (!resume) pthread_cond_wait(&ready, &gate);
        pthread_mutex_unlock(&gate);
    }
    return 0;
}

static void* read_first(void* arg) {
    romfs_read(assets[0].off, &first, sizeof first);
    return NULL;
}

static int read_asset(unsigned i) {
    unsigned value = 0;
    if (romfs_read(assets[i].off, &value, sizeof value) || value != i+1) {
        fprintf(stderr, "asset %u returned %u, expected %u\n", i, value, i+1);
        return 4;
    }
    return 0;
}

static void* read_cold(void* unused) {
    unsigned value = 0;
    int rc = romfs_read(assets[NOPEN].off, &value, sizeof value);
    return (void*)(intptr_t)(rc ? rc : value != NOPEN + 1);
}

static int blocked_open(const char* scenario) {
    int evict = !strcmp(scenario, "evict");
    unsigned warm = evict ? NOPEN : 1;
    for (unsigned i = 0; i < warm; ++i) if (read_asset(i)) return 4;
    cold_path = paths[NOPEN];
    block_at = !strcmp(scenario, "log") ? 0 : !strcmp(scenario, "probe") ? 2 : 1;
    fail_open = !strcmp(scenario, "missing");
    pthread_t cold, same;
    if (pthread_create(&cold, NULL, read_cold, NULL)) return 3;
    pthread_mutex_lock(&gate);
    while (!entered) pthread_cond_wait(&ready, &gate);
    pthread_mutex_unlock(&gate);
    /* The paused host call must leave the cache available. Checking the
       mutex first makes the failure deterministic without a timing limit. */
    if (pthread_mutex_trylock(&g_romlock.l)) return 8;
    pthread_mutex_unlock(&g_romlock.l);
    if (pthread_create(&same, NULL, read_cold, NULL)) return 3;
    for (unsigned i = 0; i < 32; ++i) if (read_asset(warm - 1)) return 4;
    pthread_mutex_lock(&gate);
    resume = 1;
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&gate);
    void *one, *two;
    pthread_join(cold, &one);
    pthread_join(same, &two);
    if ((intptr_t)one != (fail_open ? FS_NOTFOUND : 0) || two) return 9;
    if (opens != (evict ? 1 : 2) + fail_open) return 10;
    return read_asset(NOPEN);
}

static int checkpoint(void) {
    FILE* save = fopen("checkpoint.bin", "wb");
    if (!save || fputs("checkpoint", save) == EOF || fclose(save)) return 6;
    save = fopen("checkpoint.bin", "rb");
    char check[16];
    if (!save || !fgets(check, sizeof check, save) || strcmp(check, "checkpoint") || fclose(save)) return 7;
    return 0;
}

int main(int argc, char** argv) {
    const char* scenario = argc == 3 && !strcmp(argv[1], "open") ? argv[2] : NULL;
    if (scenario) argc = 1;
    struct rlimit limit;
    rlim_t wanted = argc > 1 ? (rlim_t)atoi(argv[1]) : files;
    if (getrlimit(RLIMIT_NOFILE, &limit)) return 2;
    if (limit.rlim_max < wanted) return 77;
    if (argc > 1 || limit.rlim_cur < wanted) {
        limit.rlim_cur = wanted;
        if (setrlimit(RLIMIT_NOFILE, &limit)) return 77;
    }
    /* Model a directory-backed RomFS with one small, identifiable asset per offset. */
    for (unsigned i = 0; i < files; ++i) {
        snprintf(paths[i], sizeof paths[i], "asset-%u.bin", i);
        FILE* file = fopen(paths[i], "wb");
        unsigned value = i+1;
        if (!file || fwrite(&value, sizeof value, 1, file) != 1 || fclose(file)) return 1;
        assets[i] = (RFile){.off=i*16, .size=sizeof value, .path=paths[i]};
    }
    rfiles = assets;
    nrfiles = files;
    rtotal = files*16;
    romfs_init();
    if (scenario) return blocked_open(scenario);
    if (argc == 3) {
        /* Fill the cache up to the process limit without requesting another asset. */
        unsigned count = (unsigned)atoi(argv[2]);
        for (unsigned i = 0; i < count; ++i) {
            if (read_asset(i)) return 4;
        }
        return checkpoint();
    }
    pthread_t reader;
    if (pthread_create(&reader, NULL, read_first, NULL)) return 3;
    pthread_mutex_lock(&gate);
    while (!entered) pthread_cond_wait(&ready, &gate);
    pthread_mutex_unlock(&gate);
    int status = 0;
    for (unsigned i = 1; i < files; ++i) {
        status = read_asset(i);
        if (status) break;
    }
    pthread_mutex_lock(&gate);
    resume = 1;
    pthread_cond_signal(&ready);
    pthread_mutex_unlock(&gate);
    pthread_join(reader, NULL);
    if (first != 1) { fprintf(stderr, "first asset returned %u, expected 1\n", first); return 5; }
    if (!status && argc == 2) return checkpoint();
    return status;
}
