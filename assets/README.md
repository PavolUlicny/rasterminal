# Assets

The pictures in the README, and two files that the build embeds in the binary.

## Credits

The models come from the [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) and are all [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The camera and lighting are ours.

| Pictures | Model | Credit |
| --- | --- | --- |
| `demo`, `terminal-*` | FlightHelmet | Gary Hsu, conversion |
| `gallery-camera` | AntiqueCamera | Maximillan Kamps, UX3D |
| `gallery-scifi` | SciFiHelmet | Michael Pavlovic. Norbert Nopper, conversion |
| `gallery-toycar` | ToyCar | Guido Odendahl, car. Eric Chadwick, scene |
| `gallery-boombox` | BoomBox | Microsoft |
| `gallery-corset` | Corset | Microsoft |
| `gallery-lantern` | Lantern | sbtron, Frank Galligan |

The UX3D logo on the camera is a trademark of UX3D.

## Making the pictures again

Use CC0 models whose materials rasterminal already supports in full, so the pictures stay correct. Keep the stills lossless. The gallery needs a build in `build/`, a clone of the sample assets at `$MODELS`, and ffmpeg:

```sh
still() {
  build/rasterminal --no-config --supersample 4 --size 1600x1000 --ao -o "$1.png" "${@:3}" "$MODELS/Models/$2"
  ffmpeg -i "$1.png" -c:v libwebp -lossless 1 -compression_level 6 "assets/gallery-$1.webp"
}
still camera AntiqueCamera/glTF-Binary/AntiqueCamera.glb \
  --camera-position=2.6,7.6,4.2 --camera-target=0.05,6.35,0.25 --fov 33
still scifi SciFiHelmet/glTF/SciFiHelmet.gltf --yaw 32 --pitch -5 --zoom 1.3 --shadows --ground
still toycar ToyCar/glTF-Binary/ToyCar.glb --yaw 38 --pitch -12 --zoom 1.6 --shadows --ground
still boombox BoomBox/glTF-Binary/BoomBox.glb --yaw 28 --pitch -14 --zoom 1.3 --shadows --ground
still corset Corset/glTF-Binary/Corset.glb --yaw 25 --pitch -5 --zoom 1.15 --shadows --ground
still lantern Lantern/glTF-Binary/Lantern.glb --yaw 25 --pitch -5 --zoom 1.15 --shadows --ground
```

`terminal-*` are screenshots of a 1000x1000 window with 200x100 characters, cropped to 1000x990. The font is DejaVu Sans Mono at size 6, whose 5x10 cells make each half-block square. `kitty` and `blocks` ran in kitty, and `sixel` in xterm:

```sh
rasterminal --graphics kitty --no-hud --zoom 1.02 --pitch -8 --yaw -30 --shadows --ground --ao FlightHelmet.gltf
```

`demo` is a 10 second recording of a 1920x1200 kitty window, one full turn, scaled to 1600 pixels wide at 30 frames per second:

```sh
rasterminal --spin --spin-speed 36 --max-fps 120 --zoom 1.02 --pitch -8 --yaw 223 FlightHelmet.gltf
```

The keys were `S` `G` `A` at 1.8 s, `M` at 4.2 s, `Shift+M` `I` `I` at 6 s, `Shift+I` twice at 8 s and `S` `G` `A` at 9.9 s. Press them all once before recording, because the first use of an effect can stall while the GPU backend compiles its shaders. Save the frames with Pillow at quality 75 and `kmax=1`, which stores whole frames. Keep the file under 10 MB, because GitHub served a 12 MB one without an image type. Difference frames leave smears behind the moving model, and animated AVIF decodes too slowly for smooth playback.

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
