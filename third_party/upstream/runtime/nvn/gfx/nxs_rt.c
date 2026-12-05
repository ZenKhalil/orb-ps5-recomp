// The run-time side of nxshader (nxs_rt.h).
#include "nxs_rt.h"
#include "dm.h"
#include <stdatomic.h>
#include <wchar.h>

static INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;
static int g_on;
static char g_cache[1024], g_dump[1024], g_tool[2048], g_build[1024];
static nxs_counts g_n;
static SRWLOCK g_lk = SRWLOCK_INIT;
#ifdef _WIN32
static HANDLE g_live_process;

void nxs_set_live_process(void *process) { g_live_process = process; }
#endif

static int live_process_stopped(void) {
#ifdef _WIN32
    if (g_live_process && WaitForSingleObject(g_live_process, 0) == WAIT_OBJECT_0) {
        DWORD status = 0;
        GetExitCodeProcess(g_live_process, &status);
        CloseHandle(g_live_process);
        g_live_process = NULL;
        LOG("[nxs] live shader translator exited (%lu); see %s\\nxs_live.log", (unsigned long)status, g_cache);
        return 1;
    }
#endif
    return 0;
}

static void wpath(const char *u8, wchar_t *w, int n) { if (!MultiByteToWideChar(CP_UTF8, 0, u8, -1, w, n)) w[0] = 0; }
static FILE *ufopen(const char *path, const wchar_t *mode) { wchar_t w[1100]; wpath(path, w, 1100); return _wfopen(w, mode); }
static int isdir(const char *path) { wchar_t w[1100]; wpath(path, w, 1100); DWORD a = GetFileAttributesW(w); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }
static int isfile(const char *path) { wchar_t w[1100]; wpath(path, w, 1100); DWORD a = GetFileAttributesW(w); return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY); }
static void mkdirs(const char *path) { wchar_t w[1100]; wpath(path, w, 1100); for (wchar_t *p = w + 3; *p; p++) if (*p == L'\\' || *p == L'/') { wchar_t c = *p; *p = 0; CreateDirectoryW(w, NULL); *p = c; } CreateDirectoryW(w, NULL); }
static char *slurp(const char *path, size_t *n, int nul) {
    // The live translator may atomically replace this path while replay or prewarm has it open.
    wchar_t w[1100]; wpath(path, w, 1100);
    HANDLE f = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER size;
    if (!GetFileSizeEx(f, &size) || size.QuadPart < 0 || size.QuadPart > INT32_MAX) { CloseHandle(f); return NULL; }
    DWORD len = (DWORD)size.QuadPart, got = 0;
    char *b = malloc((size_t)len + 1);
    if (b && (!ReadFile(f, b, len, &got, NULL) || got != len)) { free(b); b = NULL; }
    CloseHandle(f);
    if (b) { if (nul) b[len] = 0; *n = len; }
    return b;
}

static BOOL CALLBACK init_once(PINIT_ONCE o, PVOID a, PVOID *c) {
    (void)o; (void)a; (void)c;
    const char *e = getenv("NXRT_SHADER_CACHE");
    char repo[1024] = "";
    {   // the executable lives in <repo>/build/<tree>/bin
        wchar_t w[1024]; DWORD n = GetModuleFileNameW(NULL, w, 1024);
        if (n && n < 1024 && WideCharToMultiByte(CP_UTF8, 0, w, -1, repo, sizeof repo, NULL, NULL)) {
            for (int up = 0; up < 4; up++) { char *s = strrchr(repo, '\\'); if (s) *s = 0; }
        }
    }
    if (e && *e) snprintf(g_cache, sizeof g_cache, "%s", e);
    else if (*repo) snprintf(g_cache, sizeof g_cache, "%s\\_local\\nxshader\\cache", repo);
    const char *d = getenv("NXRT_SHADER_DUMP"); snprintf(g_dump, sizeof g_dump, "%s", d && *d ? d : "");
    if (!*g_dump) snprintf(g_dump, sizeof g_dump, "%s\\dumps", g_cache);
    const char *b = getenv("NXRT_SHADER_BUILD"); snprintf(g_build, sizeof g_build, "%s", b ? b : "");
    const char *t = getenv("NXRT_SHADER_TOOL");
    char tool_py[1100]; snprintf(tool_py, sizeof tool_py, "%s\\src\\nxshader\\nxshader.py", repo);
    if (t && *t) snprintf(g_tool, sizeof g_tool, "%s", strcmp(t, "off") ? t : "");
    else if (*repo && isfile(tool_py)) snprintf(g_tool, sizeof g_tool, "py -3 -I \"%s\" --cache \"%s\"", tool_py, g_cache);
    if (*g_cache && getenv("SWR_NXS_LIVE")) mkdirs(g_cache);   // SWR: the live translator (nvn_hook.c) fills it while the game runs
    g_on = *g_cache && isdir(g_cache);
    if (g_on) LOG("[nxs] shader cache %s; dumps to %s; on-demand translation %s", g_cache, g_dump, *g_tool ? g_tool : "off (NXRT_SHADER_TOOL)");
    return TRUE;
}
static void init(void) { InitOnceExecuteOnce(&g_once, init_once, NULL, NULL); }
int nxs_rt_enabled(void) { init(); return g_on; }
const char *nxs_rt_cache_dir(void) { init(); return g_cache; }

// ---------- the key table ----------
enum { E_UNKNOWN, E_FOUND, E_MISSING };
typedef struct ent { char key[17]; int state, dumped, failed, wait_expired; uint64_t next_look, next_dump, miss_t0; nxs_shader sh; struct ent *next; } ent;
enum { NB = 4096 };
static ent *g_tab[NB];
static ent *find(const char *key, int make) {   // g_lk held exclusively when make
    uint64_t h = 1469598103934665603ull; for (const char *k = key; *k; k++) h = (h ^ (uint8_t)*k) * 1099511628211ull;
    ent **e = &g_tab[h % NB];
    while (*e && strcmp((*e)->key, key)) e = &(*e)->next;
    if (!*e && make) { ent *n = calloc(1, sizeof *n); if (!n) die("shader table allocation failed"); snprintf(n->key, sizeof n->key, "%s", key); *e = n; }
    return *e;
}
static int chain_of(char *out, size_t n) {
    char p[1100]; snprintf(p, sizeof p, "%s\\vk\\CHAIN", g_cache);
    size_t len; char *c = slurp(p, &len, 1); if (!c) return 0;
    size_t k = 0; while (k + 1 < n && c[k] && c[k] != '\n' && c[k] != '\r') { out[k] = c[k]; k++; } out[k] = 0;
    free(c); return k > 0;
}
static int load(ent *e) {   // g_lk held: the cache's entry, when it exists and its chain is the cache's
    char base[1100], p[1200], chain[64]; snprintf(base, sizeof base, "%s\\vk\\%s", g_cache, e->key);
    snprintf(p, sizeof p, "%s.json", base); size_t jn, sn; char *j = slurp(p, &jn, 1);
    if (!j) return 0;
    snprintf(p, sizeof p, "%s.spv", base); char *s = slurp(p, &sn, 0);
    const char *c = strstr(j, "\"chain\": \"");
    int ok = s && sn >= 20 && !(sn & 3) && chain_of(chain, sizeof chain) && c && !strncmp(c + 10, chain, strlen(chain)) && c[10 + strlen(chain)] == '"';
    if (!ok) { if (s && j && c) g_n.stale++; free(j); free(s); return 0; }
    e->sh = (nxs_shader){{0}, (const uint8_t *)s, sn, j, jn}; snprintf(e->sh.key, sizeof e->sh.key, "%s", e->key);
    e->state = E_FOUND; g_n.keys++;
    return 1;
}

// ---------- on-demand translation: NXRT_SHADER_JOBS at a time (default 2, at most 4), at below-normal priority ----------
// M7: two at once halve a fresh build's first start, when the title screen and the first area ask for about a hundred run-time shaders at about 0.7 s each
typedef struct req { char key[17]; struct req *next; } req;
static req *g_q, **g_qt = &g_q; static SRWLOCK g_qlk = SRWLOCK_INIT; static CONDITION_VARIABLE g_qcv = CONDITION_VARIABLE_INIT;
static int g_qbusy, g_qthread;   // translations running, worker threads started
static DWORD WINAPI qthread(LPVOID a) {
    (void)a;
    for (;;) {
        AcquireSRWLockExclusive(&g_qlk);
        while (!g_q) { WakeAllConditionVariable(&g_qcv); SleepConditionVariableSRW(&g_qcv, &g_qlk, INFINITE, 0); }
        req *r = g_q; g_q = r->next; if (!g_q) g_qt = &g_q; g_qbusy++;
        ReleaseSRWLockExclusive(&g_qlk);
        char cmd[4096], logp[1200]; uint64_t t0 = now_ns();
        snprintf(cmd, sizeof cmd, "%s ondemand --dump \"%s\" --key %s%s%s%s", g_tool, g_dump, r->key, *g_build ? " --build \"" : "", g_build, *g_build ? "\"" : "");
        snprintf(logp, sizeof logp, "%s\\%s.log", g_dump, r->key);
#ifdef _WIN32
        wchar_t wcmd[4096], wlog[1200]; wpath(cmd, wcmd, 4096); wpath(logp, wlog, 1200);
        SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
        HANDLE lh = CreateFileW(wlog, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        STARTUPINFOW si = {sizeof si}; PROCESS_INFORMATION pi;
        si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = GetStdHandle(STD_INPUT_HANDLE); si.hStdOutput = si.hStdError = lh;
        DWORD code = 999;
        if (CreateProcessW(NULL, wcmd, NULL, NULL, TRUE, BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
            WaitForSingleObject(pi.hProcess, INFINITE); GetExitCodeProcess(pi.hProcess, &code); CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        }
        if (lh != INVALID_HANDLE_VALUE) CloseHandle(lh);
#else
        DWORD code = 999; (void)cmd; (void)logp;   /* Linux: no external shader tool */
#endif
        AcquireSRWLockExclusive(&g_lk);
        ent *e = find(r->key, 1);
        int got = code == 0 && load(e);
        if (got) { g_n.arrived++; LOG("[nxs] shader %s translated on demand in %.1f s", r->key, (now_ns() - t0) / 1e9); }
        else { e->failed = 1; g_n.failed++; LOG("[RED] shader %s: on-demand translation failed (exit %lu; %s)", r->key, (unsigned long)code, logp); }
        ReleaseSRWLockExclusive(&g_lk);
        free(r);
        AcquireSRWLockExclusive(&g_qlk); g_qbusy--; WakeAllConditionVariable(&g_qcv); ReleaseSRWLockExclusive(&g_qlk);
    }
    return 0;
}
static void request(const char *key) {
    req *r = calloc(1, sizeof *r); if (!r) return;
    snprintf(r->key, sizeof r->key, "%s", key);
    AcquireSRWLockExclusive(&g_qlk);
    *g_qt = r; g_qt = &r->next;
    const char *j = getenv("NXRT_SHADER_JOBS"); int jobs = j && *j ? atoi(j) : 2; jobs = jobs < 1 ? 1 : jobs > 4 ? 4 : jobs;
    while (g_qthread < jobs) {
        g_qthread++; HANDLE h = CreateThread(NULL, 0, qthread, NULL, 0, NULL); if (h) { SetThreadPriority(h, THREAD_PRIORITY_BELOW_NORMAL); CloseHandle(h); }
    }
    WakeAllConditionVariable(&g_qcv);
    ReleaseSRWLockExclusive(&g_qlk);
}
void nxs_rt_wait_idle(uint64_t timeout_ns) {
    uint64_t t0 = now_ns();
    AcquireSRWLockExclusive(&g_qlk);
    while ((g_q || g_qbusy) && now_ns() - t0 < timeout_ns) SleepConditionVariableSRW(&g_qcv, &g_qlk, 100, 0);
    ReleaseSRWLockExclusive(&g_qlk);
}

// The dump in DM_NVN_SHDUMP's format (nvn_mtl.m): <key>.ctl, the 0x880-byte control section (a Switch 2 block is its 0xe0 bytes, the rest zeros), <key>.code, the code area
static int publish_dump(const char *path, const void *data, size_t size) {
    wchar_t dest[1200], tmp[1200];
    wpath(path, dest, sizeof dest / sizeof *dest);
    if (!dest[0] || _snwprintf(tmp, sizeof tmp / sizeof *tmp, L"%ls.%lu.tmp", dest, (unsigned long)GetCurrentThreadId()) < 0) return 0;
    FILE *f = _wfopen(tmp, L"wb");
    if (!f) return 0;
    int ok = fwrite(data, 1, size, f) == size;
    ok = fclose(f) == 0 && ok;
    if (ok && MoveFileExW(tmp, dest, MOVEFILE_REPLACE_EXISTING)) return 1;
    DeleteFileW(tmp);
    return 0;
}
static int dump(const char *key, const NVNshaderData *sd, int first) {
    if (!sd->control) return 0;
    const uint8_t *c = sd->control;
    int s2 = nxs_nvn2_control(c);
    uint32_t ncode;
    memcpy(&ncode, c + (s2 ? 0x44 : 0x704), sizeof ncode);
    if (!sd->data || !ncode || ncode >= (1u << 24)) {
        if (first) {
            uint32_t h[3];
            memcpy(h, c, sizeof h);
            LOG("[nxs] invalid dump size for %s: header %08x/%x/%x data %#llx size %#x",
                key, h[0], h[1], h[2], (unsigned long long)sd->data, ncode);
        }
        return 0;
    }
    uint8_t ctl[0x880] = {0}; memcpy(ctl, c, s2 ? 0xe0 : 0x880);
    mkdirs(g_dump);
    char p[1200];
    snprintf(p, sizeof p, "%s\\%s.code", g_dump, key);
    if (!publish_dump(p, (const void *)(uintptr_t)sd->data, ncode)) return 0;
    // The translator scans for .ctl files. Publish that name only after the code is available in full.
    snprintf(p, sizeof p, "%s\\%s.ctl", g_dump, key);
    return publish_dump(p, ctl, sizeof ctl);
}
static const nxs_shader *get(const char *key, const NVNshaderData *sd, int *pending) {
    init();
    if (!g_on) return NULL;
    AcquireSRWLockExclusive(&g_lk);
    g_n.lookups++;
    ent *e = find(key, 1);
    if (e->state == E_FOUND) { g_n.found++; ReleaseSRWLockExclusive(&g_lk); return &e->sh; }
    uint64_t now = now_ns();
    if (e->state == E_UNKNOWN || now >= e->next_look) {   // a missing entry is looked for again twice a second (on-demand results, a build run meanwhile)
        if (load(e)) { if (e->state == E_FOUND && e->miss_t0) LOG("[nxs] shader %s is in the cache now (%.1f s after it was missed)", key, (now - e->miss_t0) / 1e9); g_n.found++; ReleaseSRWLockExclusive(&g_lk); return &e->sh; }
        e->next_look = now + 500000000ull;
    }
    int first = e->state == E_UNKNOWN;
    if (first) { e->state = E_MISSING; e->miss_t0 = now; g_n.missing_keys++; }
    int dumped = 0;
    if (!e->dumped && sd && now >= e->next_dump) {
        if (dump(key, sd, first)) {
            dumped = e->dumped = 1;
            g_n.dumped++;
            if (*g_tool) g_n.requested++;
        } else {
            // A draw can look up the same missing stage many times within a frame.
            e->next_dump = now_ns() + 500000000ull;
        }
    }
    if (pending) *pending = e->dumped && !e->failed && !e->wait_expired;
    ReleaseSRWLockExclusive(&g_lk);
    if (first || dumped) LOG("[RED] shader %s is not in the shader cache (%s)%s", key, g_cache,
                             dumped ? (*g_tool ? ": dumped, on-demand translation requested" : ": dumped (no on-demand translation: NXRT_SHADER_TOOL)") : sd ? ": could not be dumped" : "");
    if (dumped && *g_tool) request(key);
    return NULL;
}
const nxs_shader *nxs_get(const char *key) { return get(key, NULL, NULL); }
// The batch shares one deadline. Unavailable stages can still be loaded during later draws, without another blocking wait.
int nxs_wait_keys(const char (*keys)[17], int n, uint64_t timeout_ns) {
    init();
    if (!g_on || n <= 0) return 0;
    uint64_t t0 = now_ns();
    static int live_stopped;
    for (;;) {
        if (!live_stopped) live_stopped = live_process_stopped();
        int left = 0, pending = 0, expired = now_ns() - t0 >= timeout_ns;
        AcquireSRWLockExclusive(&g_lk);
        for (int i = 0; i < n; i++) {
            ent *e = find(keys[i], 1);
            if (e->state == E_FOUND) continue;
            if (!e->failed && !e->wait_expired && load(e)) {
                g_n.found++;
                if (e->miss_t0) LOG("[nxs] shader %s is in the cache now (%.1f s after it was missed; waited for)", keys[i], (now_ns() - e->miss_t0) / 1e9);
                continue;
            }
            left++;
            if (expired || (live_stopped && !*g_tool)) e->wait_expired = 1;
            if (!e->failed && !e->wait_expired) pending++;
        }
        ReleaseSRWLockExclusive(&g_lk);
        if (!pending) return left;
        Sleep(25);
    }
}
// M6 phase B: a quiet lookup for the pipeline prewarm (vk_pipe.c), whose lists may name another game version's shaders: the entry when the cache has it, else NULL, nothing
// logged and nothing marked missing (a real miss later is still logged, dumped and requested)
const nxs_shader *nxs_peek(const char *key) {
    init();
    if (!g_on || !key || strlen(key) != 16) return NULL;
    AcquireSRWLockExclusive(&g_lk);
    ent *e = find(key, 1); const nxs_shader *r = NULL;
    if (e->state == E_FOUND || (e->state == E_UNKNOWN && load(e))) r = &e->sh;
    ReleaseSRWLockExclusive(&g_lk);
    return r;
}
static int stage_key(const prog_t *p, unsigned i, char key[17]) {
    static const char hex[] = "0123456789abcdef";
    uint8_t k[8];
    if (!prog_key(p, i, k)) return 0;
    for (int j = 0; j < 8; j++) {
        key[2 * j] = hex[k[j] >> 4];
        key[2 * j + 1] = hex[k[j] & 15];
    }
    key[16] = '\0';
    return 1;
}
int nxs_resolve(const prog_t *p, unsigned i, const nxs_shader **out) {
    char key[17];
    if (!stage_key(p, i, key)) return -1;
    *out = get(key, &p->sd[i], NULL);
    return *out != NULL;
}
int nxs_prefetch(const prog_t *p, unsigned i, char key[17]) {
    int pending = 0;
    if (stage_key(p, i, key)) get(key, &p->sd[i], &pending);
    return pending;
}
void nxs_counts_get(nxs_counts *c) { AcquireSRWLockShared(&g_lk); *c = g_n; ReleaseSRWLockShared(&g_lk); }
