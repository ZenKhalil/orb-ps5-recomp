/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_AUDIO_SOURCES_H
#define ORBITALS_AUDIO_SOURCES_H

/* Direct ports, renderers and secondary system streams have independent
   packet boundaries. Advance them alongside the primary system stream.
   All list and queue accesses are protected by audio.c's queue_lock. */
typedef struct OrbitalsAudioSource {
    struct OrbitalsAudioSource *next;
    const void *owner;
    int draining;
    SwrAudioQueue queue;
} OrbitalsAudioSource;

static OrbitalsAudioSource *audio_sources;

static SwrAudioQueue *source_queue(const void *owner) {
    if (!owner) return &output_queue;
    for (OrbitalsAudioSource *s = audio_sources; s; s = s->next)
        if (s->owner == owner && !s->draining) return &s->queue;

    OrbitalsAudioSource *s = calloc(1, sizeof *s);
    if (!s || !swr_aq_init(&s->queue, output_queue.capacity)) {
        free(s);
        return NULL;
    }
    /* A short effect joining a running or idle device should not wait through
       a second startup timeout. Keep the shared startup delay on a cold open. */
    if (!output_queue.buffer_frames || !output_queue.catchup_margin)
        s->queue.waiting = output_queue.primed ? output_queue.prime_timeout : output_queue.waiting;
    s->owner = owner;
    s->next = audio_sources;
    audio_sources = s;
    return &s->queue;
}

int orbitals_audio_threaded(void) {
    return __atomic_load_n(&worker_running, __ATOMIC_ACQUIRE);
}

/* Each system stream has one clock writer. Direct port writers serialize
   on g_aout_lk. Only the consumer can change the available room between
   this check and submission, and it can only increase it. */
unsigned orbitals_audio_room(const void *owner, unsigned limit) {
    pm_lock(&queue_lock);
    if (!owner) audio_poll_primary();
    SwrAudioQueue *q = source_queue(owner);
    unsigned capacity = q ? q->capacity : 0;
    /* During a long stall, allow one reserve beyond the catch-up
       threshold so a whole guest packet can clear the producer ring. */
    if (limit && output_queue.buffer_frames && output_queue.catchup_margin)
        /* Leave room for up to 300 ms of overdue system mixer writes. */
        limit = output_queue.buffer_frames + 3 * limit;
    else if (limit && q && q->stall_frames) limit += q->reserve;
    if (limit && limit < capacity) capacity = limit;
    unsigned room = q && q->count < capacity ? capacity - q->count : 0;
    pm_unlock(&queue_lock);
    return room;
}

void orbitals_audio_detach(const void *owner) {
    pm_lock(&queue_lock);
    for (OrbitalsAudioSource *s = audio_sources; s; s = s->next)
        if (s->owner == owner) s->owner = NULL;
    pm_unlock(&queue_lock);
}

static void free_source(OrbitalsAudioSource **link) {
    OrbitalsAudioSource *s = *link;
    *link = s->next;
    swr_aq_free(&s->queue);
    free(s);
}

/* Unlike closing a port, flushing cancels its unrendered tail. Audio
   already mixed into the shared hardware ring belongs to all sources. */
void orbitals_audio_flush_source(const void *owner) {
    if (!owner) return;
    pm_lock(&queue_lock);
    for (OrbitalsAudioSource **link = &audio_sources; *link;) {
        if ((*link)->owner == owner) free_source(link);
        else link = &(*link)->next;
    }
    pm_unlock(&queue_lock);
}

/* Only an explicit restart on the guest clock separates two sounds.
   A delayed write on a continuous stream must keep its original place.
   Let the previous sound finish at its scheduled time, even when the
   next one arrives before the first has reached the speakers. */
void orbitals_audio_restart_source(const void *owner) {
    if (!owner || !orbitals_audio_threaded()) return;
    pm_lock(&queue_lock);
    if (!output_queue.auto_reserve || !output_queue.primed) goto done;
    SwrAudioQueue *q = NULL;
    unsigned tails = 0;
    for (OrbitalsAudioSource *s = audio_sources; s; s = s->next) {
        if (s->owner != owner) continue;
        if (s->draining) ++tails;
        else q = &s->queue;
    }
    if (!q) goto done;
    if (q->count || q->primed) {
        /* Bound work during a stalled device. If space is unavailable,
           keep both packets in order in the original queue. */
        if (tails >= 8 || q->count > 300 * 48) goto done;
        OrbitalsAudioSource *tail = calloc(1, sizeof *tail);
        if (!tail) goto done;
        tail->queue = *q;
        tail->queue.capacity = q->count ? q->count : 1;
        tail->queue.pcm = malloc(tail->queue.capacity * 2 * sizeof(float));
        if (!tail->queue.pcm) { free(tail); goto done; }
        unsigned first = q->capacity - q->head;
        if (first > q->count) first = q->count;
        memcpy(tail->queue.pcm, q->pcm + 2 * q->head, first * 2 * sizeof(float));
        memcpy(tail->queue.pcm + 2 * first, q->pcm, (q->count - first) * 2 * sizeof(float));
        tail->queue.head = 0;
        tail->owner = owner;
        tail->draining = 1;
        tail->next = audio_sources;
        audio_sources = tail;
    }
    *q = (SwrAudioQueue){ .pcm = q->pcm, .capacity = q->capacity, .rate = 1 };
done:
    pm_unlock(&queue_lock);
}

/* Check before rendering, under queue_lock. Even silent guest PCM or a
   fade in progress pins the other port to the current device timeline. */
static int secondary_active(void) {
    for (OrbitalsAudioSource *s = audio_sources; s; s = s->next)
        if (s->queue.primed || s->queue.count) return 1;
    return 0;
}

/* Only the tail of a long interruption is replaceable. Keep all guest
   PCM (including zeros) and fade-outs on their original timeline. */
static int mixer_starved(void) {
    const SwrAudioQueue *q = &output_queue;
    if (!q->catchup_margin || !q->recovery_frames || q->primed || q->count) return 0;
    /* A packet before the long-stall threshold, or a repeat in the same burst. */
    return q->stall_frames || q->since_push + SWR_AUDIO_FRAMES >= 2 * q->reserve;
}

/* Check after rendering, still under queue_lock. A fade can end mid-block.
   During the first gap, start one tick earlier only when the device
   already has its full reserve. */
static unsigned mixer_empty_tail(int primary_only) {
    const SwrAudioQueue *q = &output_queue;
    if (!primary_only || !q->empty_tail || !q->recovery_frames || q->primed) return 0;
    if (q->stall_frames || q->since_push + SWR_AUDIO_FRAMES >= 2 * q->reserve)
        return q->empty_tail;
    if (q->since_push + 2 * SWR_AUDIO_FRAMES >= 2 * q->reserve &&
        orbitals_audio_ps5_queued_bytes() / 4 >= q->reserve)
        return q->empty_tail;
    return 0;
}

/* Mix once per device tick, before applying the shared peak limiter. */
static unsigned render_sources(float *pcm, int smooth) {
    swr_aq_render(&output_queue, pcm, SWR_AUDIO_FRAMES, smooth);
    unsigned depth = output_queue.count;
    for (OrbitalsAudioSource **link = &audio_sources; *link;) {
        OrbitalsAudioSource *s = *link;
        SwrAudioQueue *q = &s->queue;
        if ((!s->owner || s->draining) && !q->count && !q->primed) {
            free_source(link);
            continue;
        }
        q->prime = output_queue.prime;
        q->prime_timeout = output_queue.prime_timeout;
        q->buffer_frames = output_queue.buffer_frames;
        q->auto_reserve = output_queue.auto_reserve;
        q->reserve = output_queue.reserve;
        q->catchup_margin = output_queue.catchup_margin;
        q->native_rate = output_queue.native_rate;
        q->clock_ratio = output_queue.clock_ratio;
        float block[SWR_AUDIO_FRAMES * 2];
        swr_aq_render(q, block, SWR_AUDIO_FRAMES, smooth);
        for (unsigned i = 0; i < SWR_AUDIO_FRAMES * 2; ++i) pcm[i] += block[i];
        if (q->count > depth) depth = q->count;
        link = &s->next;
    }
    return depth;
}

#endif
