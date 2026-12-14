Description
===========

High Quality DeNoise 3D performs a 3-way low-pass filter, which can
completely remove high-frequency noise while minimizing blending
artifacts.

Frames must be filtered one after another (each depends on the previous
result). Within a frame the planes and the rows run on as many threads
as the VapourSynth core uses: a row starts as soon as the row above is
far enough ahead. The output does not depend on the number of threads.
At 1080p (YUV420P8) this gives about 4.5 times the single-thread speed
with 8 threads; for still more throughput the video can be divided into
chunks at scene changes and filtered with several instances.

This is a port of the Hqdn3d Avisynth plugin version 0.11, which is in
turn based on the filter with the same name from mplayer.


Usage
=====
::

    hqdn3d.Hqdn3d(clip clip, [float lum_spac, float chrom_spac, float lum_tmp, float chrom_tmp, int restart_lap])


Parameters:
    *clip*
        A clip to process. It must have constant format and dimensions,
        8 to 16 bit integer samples, and it must not be RGB. Gray and
        YUV with any subsampling are supported.

        The filter strengths below are always on the 8 bit scale,
        independent of the bit depth of the clip: ``lum_spac=4`` removes
        the same amount of noise from a 10 or 16 bit clip as from the
        same picture in 8 bit, so scripts do not need to be changed when
        switching the bit depth. Internally the samples are processed as
        24 bit fixed point numbers; from 12 bit on the coefficient tables
        resolve single source LSBs, so fine high bit depth noise is
        filtered as well.

    *lum_spac*
        Luma spatial filter strength. Must be between 0 and 255.

        Default: 4.0.

    *chrom_spac*
        Chroma spatial filter strength. Must be between 0 and 255.

        Default: lum_spac * 0.75.

    *lum_tmp*
        Luma temporal filter strength. Must be between 0 and 255.

        Default: lum_spac * 1.5.

    *chrom_tmp*
        Chroma temporal filter strength. Must be between 0 and 255.

        Default when lum_spac is 0: chrom_spac * 1.5.

        Default when lum_spac is not 0: lum_tmp * chrom_spac / lum_spac.

    *restart_lap*
        Whenever a frame is requested out of order, restart filtering
        this many frames before. While seeking still slightly affects
        the content of the frames returned, this should reduce the
        disturbance to an unnoticable level. 

        Default: max(2, int(1 + max(lum_tmp, chrom_tmp)))


Installation
============

Prebuilt wheels for Windows x64, Linux x86_64 and macOS arm64 are
attached to each `GitHub release
<https://github.com/Selur/vapoursynth-hqdn3d/releases>`_::

    pip install vapoursynth_hqdn3d-*.whl

The plugin uses the VapourSynth API 4 (VapourSynth R55 or newer).


Testing
=======

``test/test_hqdn3d.py`` runs the plugin on synthetic clips: it checks
that 8 to 16 bit clips are filtered consistently, that out of range
samples are handled and that unsupported formats are rejected. It needs
the ``vapoursynth`` Python module and ``numpy``::

    python3 test/test_hqdn3d.py build/libhqdn3d.so

An older build of the plugin can be passed as second argument; the 8 bit
output must then match it bit for bit.


Compilation
===========

Meson and Ninja are required. The VapourSynth API 4 headers are
bundled, a system installation of VapourSynth is optional.

::

    meson setup build
    ninja -C build

On macOS the plugin is built as ``libhqdn3d.dylib``, which is the only
extension VapourSynth autoloads there.


License
=======

GNU GPL v2, like the Avisynth plugin.
