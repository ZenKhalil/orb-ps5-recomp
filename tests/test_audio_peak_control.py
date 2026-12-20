"""Measure the actual PCM16 sent to the device around sudden loud effects."""

import cmath
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def peak_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("host playback requires a POSIX compiler")
    work = tmp_path_factory.mktemp("peaks")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "probe.c"
    source.write_text(r"""
#include "audio.c"
volatile int g_quit;
static unsigned pos;
static int16_t result[6400*2];
void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){}
void plat_sleep_ns(i64 n){ exit(2); }
u64 plat_ns(void){ return 0; }
int orbitals_audio_ps5_open(void){ return 1; }
uint32_t orbitals_audio_ps5_queued_bytes(void){ return 0; }
uint64_t orbitals_audio_ps5_requested_frames(void){ return 0; }
uint32_t orbitals_audio_ps5_pcm_frames(void){ return 0; }
int orbitals_audio_ps5_pad(uint32_t frames){ abort(); }
int orbitals_audio_ps5_write_bridge(const int16_t *p,uint32_t n){ abort(); }
int orbitals_audio_ps5_write_s16(const int16_t *p,uint32_t n){
    if(pos+n>6400) exit(3);
    memcpy(result+pos*2,p,n*2*sizeof *p);
    pos+=n;
    return 0;
}
int main(int argc,char **argv){
    unsigned at=720+atoi(argv[1]), block=atoi(argv[2]);
    int mode=atoi(argv[3]);
    worker_running=1;
    float data[6400*2];
    for(unsigned i=0;i<6400;i++){
        data[2*i]=.5f;
        data[2*i+1]=-.25f;
    }
    data[2*at+1]=-3.f;
    if(mode==1){
        for(unsigned i=at;i<at+960;i+=13) data[2*i+1]=(i&1) ? 5.f : -2.f;
    }else if(mode==2){
        data[2*at+1]=NAN; data[2*at+3]=INFINITY; data[2*at+5]=-INFINITY;
    }else if(mode==3){
        swr_audio_volume_set(50);
    }else if(mode==4){
        swr_audio_volume_set(0);
    }else if(mode==8 || mode==9){
        /* A steady front center with a burst on front and rear right.
           Left carries only center, including after the stereo limiter. */
        for(unsigned i=0;i<6400;i++){
            float ch[6]={0,0,.2f,0,0,0};
            if(i>=at && i<at+960){ ch[1]=.65f; ch[5]=.4f; }
            if(mode==9) orbitals_focus_surround(ch,6);
            data[2*i]=ch[0]; data[2*i+1]=ch[1];
            orbitals_smx_add_surround(ch,6,data+2*i,data+2*i+1);
        }
    }else if(mode==10 || mode==11){
        /* A pair of close peaks, then four more in the same burst.
           Leave one channel steady to measure the linked gain. */
        data[2*at+1]=-1.75f;
        data[2*(at+8)+1]=-1.75f;
        for(unsigned j=1;j<=4;j++) data[2*(at+8+160*j)+1]=-1.75f;
        if(mode==11) for(unsigned i=0;i<6400;i++){
            float left=data[2*i]; data[2*i]=data[2*i+1]; data[2*i+1]=left;
        }
    }else if(mode==12){
        for(unsigned i=at;i<6400;i+=160) data[2*i+1]=-1.75f;
    }else if(mode>=100){
        dialogue_focus=1+(mode&1);
        int scene=(mode-100)/2;
        for(unsigned i=0;i<6400;i++){
            float v=(scene==2 ? .60f : scene==3 ? 0.f : .06f)*sinf(i*.026179939f);
            data[2*i]=v;
            data[2*i+1]=scene==1 ? -v : v;
            if(scene==4 && i==4800) data[2*i+1]=12.f;
            if(scene==5 && i==4800) data[2*i+1]=NAN;
            if(scene==6 && i==4800) data[2*i+1]=.65f;
            if(scene==7 && i==4800) data[2*i]=.65f;
        }
    }else if(mode>=13){
        /* An effect repeated every 10-25 ms over a steady reference. */
        for(unsigned i=at;i<at+3601;i+=(mode-11)*240) data[2*i+1]=-2.f;
    }else if(mode>=5){
        /* A sustained loud mix followed by a louder, one-sided burst.
           Move the first onset inside and outside the lookahead window. */
        unsigned span=mode==5 ? at : mode==6 ? 10 : 47;
        for(unsigned i=at-span;i<6400;i++) data[2*i]=4.f;
        for(unsigned i=at;i<at+960;i+=13) data[2*i+1]=-16.f;
    }
    for(unsigned i=0;i<6400;i+=block) host_write(data+i*2,6400-i<block ? 6400-i : block);
    if(pos!=6400) return 4;
    return fwrite(result,sizeof *result,2*pos,stdout)==2*pos ? 0 : 5;
}
""")
    binary = work / "peaks"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


def capture(binary, offset, size=240, mode=0):
    raw = subprocess.check_output([binary, str(offset), str(size), str(mode)], timeout=5)
    return memoryview(raw).cast("h")


@pytest.mark.parametrize("offset", [0, 1, 47, 120, 239])
def test_effect_does_not_click_on_the_other_channel(peak_probe, offset):
    pcm = capture(peak_probe, offset)
    left, right = pcm[::2], pcm[1::2]
    assert max(abs(a - b) for a, b in zip(left[240:], left[241:])) <= 345
    onset = 720 + offset + 48
    assert list(left[:48]) == [0] * 48
    assert left[48] == left[onset - 48] == 16384
    assert 27_000 < -right[onset] <= 29_491
    assert abs(left[onset] * 6 + right[onset]) <= 4
    assert left[-1] > 12_000
    assert all(a <= b for a, b in zip(left[onset:], left[onset + 1:]))


def test_quiet_channel_recovers_after_an_isolated_effect(peak_probe):
    # A steady, quieter signal on the left exposes the stereo limiter gain.
    # Keep the slow release between rapid peaks, then recover more quickly.
    left = capture(peak_probe, 0)[::2]
    onset = 720 + 48
    assert 10_900 < left[onset + 80 * 48] < 11_500
    assert left[onset + 115 * 48] > 13_500


@pytest.mark.parametrize("offset", [0, 47, 239])
def test_center_survives_competing_surround_effects(peak_probe, offset):
    original = capture(peak_probe, offset, mode=8)
    focused = capture(peak_probe, offset, mode=9)
    assert focused == capture(peak_probe, offset, 17, mode=9)
    assert max(map(abs, focused)) <= 29_491
    onset = 720 + offset + 48
    assert focused[2 * (onset - 60)] == original[2 * (onset - 60)]
    for i in range(onset, onset + 960):
        center, right = focused[2*i:2*i+2]
        old_center, old_right = original[2*i:2*i+2]
        assert center > old_center > 0
        # Subtract the common center before comparing the effect level.
        ratio = ((right - center) / center) / ((old_right - old_center) / old_center)
        assert ratio == pytest.approx(2 ** -0.5, abs=0.001)


@pytest.mark.parametrize("size", [1, 17, 64, 239])
def test_rapid_peaks_are_independent_of_block_size(peak_probe, size):
    pcm = capture(peak_probe, 239, size, 1)
    assert max(map(abs, pcm)) <= 29_491
    assert pcm == capture(peak_probe, 239, 240, 1)


def test_invalid_values_volume_and_mute(peak_probe):
    pcm = capture(peak_probe, 0, mode=2)
    assert list(pcm[768*2:771*2]) == [16384, 0] * 3
    assert list(pcm[-2:]) == [16384, -8192]
    full, half = capture(peak_probe, 0), capture(peak_probe, 0, mode=3)
    assert max(abs(x - 2*y) for x, y in zip(full, half)) <= 1
    assert not any(capture(peak_probe, 0, mode=4))


@pytest.mark.parametrize("mode", [5, 6, 7], ids=["sustained", "10-frames", "47-frames"])
@pytest.mark.parametrize("offset", [0, 1, 47, 120, 239])
def test_overlapping_peaks_ramp_from_the_limited_gain(peak_probe, mode, offset):
    pcm = capture(peak_probe, offset, mode=mode)
    assert pcm == capture(peak_probe, offset, 17, mode)
    left, right = pcm[::2], pcm[1::2]
    peak = 720 + offset + 48
    start = peak - {5: 48, 6: 10, 7: 47}[mode]
    # With constant left input the largest allowed change is the output
    # ceiling spread over the 48-frame attack, plus one quantization step.
    assert max(abs(a - b) for a, b in zip(left[start:], left[start + 1:])) <= 616
    assert max(map(abs, pcm)) <= 29_491
    assert -right[peak] > 29_000
    assert abs(left[peak] * 4 + right[peak]) <= 3
    assert left[-1] > 28_000


@pytest.mark.parametrize("offset", [0, 47, 120, 239])
def test_overlapping_peaks_keep_click_energy_low(peak_probe, offset):
    # A constant left input has no high-frequency content. A loud transient
    # on the right can introduce a broadband click through the linked gain.
    left = capture(peak_probe, offset, mode=5)[::2]
    size = 96  # 2 ms at 48 kHz, with 500 Hz frequency bins
    window = [0.5 - 0.5 * math.cos(math.tau * i / (size - 1)) for i in range(size)]
    scale = size * sum(w * w for w in window)
    # Measure the 8–20 kHz band of each short-time spectrum around the attack.
    bins = [[w * cmath.exp(-1j * math.tau * k * i / size) for i, w in enumerate(window)]
            for k in range(16, 41)]
    for start in range(660 + offset, 828 + offset, 12):
        block = left[start:start + size]
        power = sum(abs(sum(x * w for x, w in zip(block, row))) ** 2 for row in bins)
        rms = math.sqrt(2 * power / scale) / 32768
        assert rms < 0.0015


@pytest.mark.parametrize("offset", [0, 1, 47, 120, 239])
def test_peak_train_does_not_repeatedly_duck_the_other_channel(peak_probe, offset):
    pcm = capture(peak_probe, offset, mode=10)
    assert pcm == capture(peak_probe, offset, 17, mode=10)
    swapped = capture(peak_probe, offset, mode=11)
    assert pcm[::2] == swapped[1::2] and pcm[1::2] == swapped[::2]
    assert max(map(abs, pcm)) <= 29_491
    left = pcm[::2]
    first = 720 + offset + 48
    last = first + 8 + 4*160
    assert max(left[first+8:last+1]) < 8192
    assert left[last+40*48] > 11_500
    assert all(a <= b for a, b in zip(left[last:], left[last+1:]))


def test_sustained_peaks_do_not_pin_the_limiter(peak_probe):
    pcm = capture(peak_probe, 0, mode=12)
    assert pcm == capture(peak_probe, 0, 17, mode=12)
    left = pcm[::2]
    first = 720 + 48
    assert max(left[first+160:first+1600]) < 8192
    assert max(left[first+4800:first+5280]) > 8192
    assert max(map(abs, pcm)) <= 29_491


@pytest.mark.parametrize("spacing", [480, 720, 960, 1200])
def test_spaced_effects_do_not_pump_between_hits(peak_probe, spacing):
    mode = 11 + spacing // 240
    pcm = capture(peak_probe, 239, mode=mode)
    assert pcm == capture(peak_probe, 239, 17, mode)
    first = 720 + 239 + 48
    last = first + (3600 // spacing) * spacing
    left = pcm[::2]
    between = left[first + spacing:last + 1]
    assert max(between) - min(between) <= 2
    assert max(map(abs, pcm)) <= 29491
    assert left[-1] > left[last] + 800

def test_dialogue_balance_levels_and_delay(peak_probe):
    def measure(mode):
        pcm = capture(peak_probe, 0, mode=mode)
        assert next(i for i, x in enumerate(pcm[::2]) if x) == 49
        return math.sqrt(sum(x*x for x in pcm[-1920:]) / 1920)
    center, side, loud = (20 * math.log10(measure(i+1) / measure(i)) for i in (100, 102, 104))
    assert 4 < center < 5
    assert 2 < center-side < 2.3
    assert -1.2 < loud < -1
    assert not any(capture(peak_probe, 0, mode=107))


@pytest.mark.parametrize("mode", [101, 103, 105, 109, 111, 113])
def test_dialogue_balance_packet_invariance(peak_probe, mode):
    data = capture(peak_probe, 0, mode=mode)
    for n in (1, 17, 137):
        assert data == capture(peak_probe, 0, n, mode)
    assert max(map(abs, data)) <= 29492
    if mode == 113:
        swapped = capture(peak_probe, 0, mode=115)
        assert data[::2] == swapped[1::2]
        assert data[1::2] == swapped[::2]
        assert data[2*(4800+48)+1] <= 21300
