/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_OPUS_ABI_H
#define ORBITALS_OPUS_ABI_H

#include <stdint.h>

typedef int32_t opus_int32;
typedef int16_t opus_int16;

typedef struct OpusDecoder OpusDecoder;
typedef struct OpusMSDecoder OpusMSDecoder;

#define OPUS_RESET_STATE 4028

OpusDecoder *opus_decoder_create(
    opus_int32 rate, int channels, int *error);

void opus_decoder_destroy(OpusDecoder *decoder);

int opus_decoder_get_size(int channels);

int opus_decoder_ctl(OpusDecoder *decoder, int request, ...);

int opus_decode(
    OpusDecoder *decoder, const unsigned char *data,
    opus_int32 len, opus_int16 *pcm,
    int frame_size, int decode_fec);

OpusMSDecoder *opus_multistream_decoder_create(
    opus_int32 rate, int channels, int streams,
    int coupled_streams, const unsigned char *mapping,
    int *error);

void opus_multistream_decoder_destroy(OpusMSDecoder *decoder);

opus_int32 opus_multistream_decoder_get_size(
    int streams, int coupled_streams);

int opus_multistream_decoder_ctl(
    OpusMSDecoder *decoder, int request, ...);

int opus_multistream_decode(
    OpusMSDecoder *decoder, const unsigned char *data,
    opus_int32 len, opus_int16 *pcm,
    int frame_size, int decode_fec);

#endif
