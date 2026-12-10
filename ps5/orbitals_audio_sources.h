/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_AUDIO_SOURCES_H
#define ORBITALS_AUDIO_SOURCES_H

/* Direct ports, renderers and secondary system streams have independent
   packet boundaries. Advance them alongside the primary system stream.
   All list and queue accesses are protected by audio.c's queue_lock. */
typedef struct OrbitalsAudioSource {
    struct OrbitalsAudioSource *next;
    const void *owner;
    SwrAudioQueue queue;
} OrbitalsAudioSource;

static OrbitalsAudioSource *audio_sources;

static SwrAudioQueue *source_queue(const void *owner) {
    if (!owner) return &output_queue;
    for (OrbitalsAudioSource *s = audio_sources; s; s = s->next)
        if (s->owner == owner) return &s->queue;

    OrbitalsAudioSource *s = calloc(1, sizeof *s);
    if (!s || !swr_aq_init(&s->queue, output_queue.capacity)) {
        free(s);
        return NULL;
    }
    /* A short effect joining a running or idle device should not wait through
       a second startup timeout. Keep the shared startup delay on a cold open. */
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
    SwrAudioQueue *q = source_queue(owner);
    unsigned capacity = q ? q->capacity : 0;
    /* During a long stall, allow one reserve beyond the catch-up
       threshold so a whole guest packet can clear the producer ring. */
    if (limit && q && q->stall_frames) limit += q->reserve;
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
    for (OrbitalsAudioSource **link = &audio_sources; *link; link = &(*link)->next) {
        if ((*link)->owner == owner) {
            free_source(link);
            break;
        }
    }
    pm_unlock(&queue_lock);
}

/* Mix once per device tick, before applying the shared peak limiter. */
static unsigned render_sources(float *pcm, int smooth) {
    swr_aq_render(&output_queue, pcm, SWR_AUDIO_FRAMES, smooth);
    unsigned depth = output_queue.count;
    for (OrbitalsAudioSource **link = &audio_sources; *link;) {
        OrbitalsAudioSource *s = *link;
        SwrAudioQueue *q = &s->queue;
        if (!s->owner && !q->count && !q->primed) {
            free_source(link);
            continue;
        }
        q->prime = output_queue.prime;
        q->prime_timeout = output_queue.prime_timeout;
        q->reserve = output_queue.reserve;
        q->catchup_margin = output_queue.catchup_margin;
        float block[SWR_AUDIO_FRAMES * 2];
        swr_aq_render(q, block, SWR_AUDIO_FRAMES, smooth);
        for (unsigned i = 0; i < SWR_AUDIO_FRAMES * 2; ++i) pcm[i] += block[i];
        if (q->count > depth) depth = q->count;
        link = &s->next;
    }
    return depth;
}

#endif
