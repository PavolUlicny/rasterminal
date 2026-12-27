# Assets

Images used in the [project README](../README.md), and two files the build embeds in the
binary. Run the commands below from the repository root.

## Files

| File | Description |
| --- | --- |
| `demo.gif` | Terminal recording at the top of the README: BoomBox spinning in half-block graphics, then shadows and the ground catcher, the Solid style and the normals inspection view |
| `demo.tape` | vhs script that records the frames of `demo.gif` |
| `style-pbr.png`, `style-solid.png`, `style-unlit.png`, `style-wireframe.png` | BoomBox in each style |
| `inspect-normals.png` | BoomBox in the normals inspection view |
| `lighting.png` | FlightHelmet with shadows, the ground shadow catcher and ambient occlusion |
| `studio_kontrast_04_1k.hdr` | Default environment light, embedded in the binary |
| `blue_noise_64_rgba.bin` | Blue noise for dithering the 8-bit output, embedded in the binary |

## Models

Both models come from the [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
at commit `2bac6f8c57bf471df0d2a1e8a8ec023c7801dddf`, the commit `tests/scenes/manifest.txt`
pins. `tools/fetch_scenes.py` downloads them and checks their SHA-256:

```sh
python3 tools/fetch_scenes.py --set parity   # BoomBox, with the rest of the parity set
python3 tools/fetch_scenes.py --set perf     # FlightHelmet
```

The script prints one `name<TAB>path` line per scene. These shell variables hold the two paths
for the commands below:

```sh
BOOMBOX=$(python3 tools/fetch_scenes.py --set parity | awk '$1 == "BoomBox" { print $2 }')
FLIGHT=$(python3 tools/fetch_scenes.py --set perf | awk '$1 == "FlightHelmet" { print $2 }')
export BOOMBOX FLIGHT
```

Credits and licenses, as the sample repository states them:

- [Boom Box](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/BoomBox):
  © 2017 Microsoft, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode).
- [Flight Helmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet):
  © 2018 Gary Hsu, conversion from Maya,
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode).

## Regenerate the stills

Build rasterminal first (see the README's build section). The stills were rendered at commit
`8e331ea0` on the GPU backend, which `--backend auto` picked: an AMD Radeon 780M with Mesa
25.2.8's RADV driver.

```sh
for style in pbr solid unlit wireframe; do
  ./build/rasterminal --no-config --output assets/style-$style.png --size 480x360 \
    --style $style --yaw 30 --pitch -15 --zoom 1.4 "$BOOMBOX"
done
./build/rasterminal --no-config --output assets/inspect-normals.png --size 480x360 \
  --inspect normals --yaw 30 --pitch -15 --zoom 1.4 "$BOOMBOX"
./build/rasterminal --no-config --output assets/lighting.png --size 480x360 \
  --shadows --ground --ao --yaw -30 --pitch -15 --zoom 0.9 "$FLIGHT"
```

`--no-config` keeps a personal config file out of the images. The Unlit style shows no PLAY
panel, because the panel is emissive and its base color is black.

## Regenerate the demo GIF

The recording needs [vhs](https://github.com/charmbracelet/vhs) and ffmpeg. The GIF was made
with vhs v2.0.1, ttyd 1.7.4 and ffmpeg 6.1.1, on the same machine and commit as the stills.

```sh
mkdir -p build/demo
rm -rf build/demo/frames
vhs assets/demo.tape
ffmpeg -framerate 12 -i build/demo/frames/frame-text-%05d.png \
  -vf "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  assets/demo.gif
```

vhs writes each frame as two PNG layers, `frame-text-*` and `frame-cursor-*`. rasterminal
hides the cursor, so the cursor layer stays empty and the GIF uses the text layer alone. Encoding
those lossless frames keeps the GIF near 3 MB; encoding vhs's own MP4 output nearly doubles
it, because the video compression noise changes pixels in every frame.

A new recording is not byte-identical to `demo.gif`, because the spin angle in each frame depends
on how fast vhs and rasterminal start.

## Embedded files

`studio_kontrast_04_1k.hdr` is the 1024 by 512 Radiance HDR of
[Studio Kontrast 04](https://polyhaven.com/a/studio_kontrast_04) by Grzegorz Wronkowski, from
Poly Haven, downloaded unchanged from
<https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_kontrast_04_1k.hdr>. It is
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). SHA-256:
`fa2bf4c90b38f3ff11a908e8b750dfdb51a309f14318f41aefe39ce47087b819`.

`blue_noise_64_rgba.bin` holds the 64 by 64 texels of `Data/64_64/LDR_RGBA_0.png` from Christoph
Peters' [free blue noise textures](http://momentsingraphics.de/BlueNoise.html)
(<http://momentsingraphics.de/Media/BlueNoise/FreeBlueNoiseTextures.zip>), as raw 8-bit RGBA rows,
top row first. Only the PNG decoding changed the data. It is
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). SHA-256:
`b1f072a97f14c56a79a07d60945634f7a4896dcc9846399e530cea8d247e7155`.

`rasterminal_embed` calls in `src/CMakeLists.txt` embed both files. [`THIRD_PARTY_NOTICES`](../THIRD_PARTY_NOTICES)
carries their notices.
