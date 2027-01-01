# Compatibility and troubleshooting

`rasterminal --bench 1 model.glb` prints the backend and device in use. Include that line in bug reports.

## Terminals

| Protocol | Terminals |
| --- | --- |
| Kitty graphics | kitty, Ghostty, WezTerm, Konsole, Rio, and VS Code with `terminal.integrated.enableImages` on |
| Sixel | foot, Contour, mlterm, mintty, Tabby, Windows Terminal 1.22 or newer, `xterm -ti vt340` |
| Block characters | Any terminal with UTF-8 and ANSI color, including the Windows 10 console |

rasterminal asks the terminal what it can draw, so others with these protocols work too. `--graphics` picks a protocol yourself, and `--color` sets the color depth.

**The image is blocky.** The terminal reports neither kitty graphics nor sixel, or you are inside tmux or GNU screen. Pixel graphics do not work through those, so run rasterminal outside them for full resolution. In zellij they work locally but not over SSH. Over SSH into a Windows machine only block characters work, in any terminal, because the Windows console in between drops pixel graphics.

**Boxes or gaps in a picture of block characters.** The font lacks some of them. `--glyphs reduced` draws with the two that nearly every font has.

**Colors look wrong or banded.** rasterminal found only 256 colors. Try `--color truecolor`.

**Images are small in xterm.** xterm limits them to 1000x1000 pixels. Start it with `xterm -ti vt340 -xrm '*maxGraphicSize: 4000x4000'`.

**Escape does nothing in GNU screen.** screen holds the key back until the next one while a program uses the mouse. Close the help with `?` instead.

**The picture gets blurry while it moves.** The connection or the computer is too slow for whole frames, so rasterminal shrinks them to keep the motion smooth, and sends the sharp picture when nothing moves. `--motion-quality 100` keeps every frame sharp and lets the frame rate fall. `--target-fps` sets the frame rate to aim for.

**It is slow over SSH.** A smaller window sends less. Kitty graphics gets larger and more frequent frames through a slow connection than sixel, so prefer a terminal that has it.

**It runs at 10 frames a second and looks coarse over SSH.** tmux before 3.6, GNU screen, zellij, mosh and the console of a Windows machine you connect to answer for the terminal, so rasterminal cannot measure the connection. While something moves it stays at a rate and a quality that slow ones can take, and it sharpens the picture when the movement stops. tmux 3.6 and later do not have this limit. On a fast connection, set `--target-fps` yourself, which lifts both.

**Redirected input or output.** On Linux and macOS the viewer draws on the controlling terminal, so stdin and stdout can be redirected. On Windows both must be the console. `--output`, `--bench`, `--info` and `--formats` need no terminal.

## GPUs

rasterminal uses Metal on Macs with Apple silicon and Vulkan 1.2 elsewhere. Without a usable GPU it draws on the CPU and says why. The image looks the same.

- `--gpu` picks a device by index, by part of its name, or by API with `metal` or `vulkan`.
- `--backend cpu` skips the GPU.
- Linux needs a Vulkan driver and the loader `libvulkan.so.1`, often in a package named `libvulkan1`. Windows drivers include it.
- Some GPUs lack a feature rasterminal needs, descriptor indexing, and use the CPU: Raspberry Pi 4 and 5, PowerVR, Mali Bifrost, and Intel Ivy Bridge to Broadwell on Linux.

**Intel Macs** draw on the CPU. With a Vulkan loader and MoltenVK installed, rasterminal uses the GPU through them. Nobody has confirmed that on a real Intel Mac yet, so [reports](https://github.com/PavolUlicny/rasterminal/issues) help. MoltenVK 1.4.2 prints false warnings about blending.

**Apple silicon** can also run `--gpu vulkan`, through MoltenVK or KosmicKrisp.

## CPUs

The CPU backend uses every core and the CPU's vector instructions: SSE2, SSE4 or AVX2 on x86, NEON on arm64, and those of POWER8, LoongArch and IBM z14. Other CPUs run plain code. x86 release binaries choose at startup.

## Windows

- Use Windows Terminal 1.22 or newer for full-resolution images. The older console shows block characters.
- Paths with non-ASCII characters need Windows 10 1903 or newer.
- Paths of 260 characters or more need [long paths](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation#enable-long-paths-in-windows-10-version-1607-and-later) enabled.

## Rendering limits

- Glass shows what is on screen behind it. It cannot refract things outside the view or hidden behind other objects, and glass seen through glass is not refracted.
- With `--shadows`, light shines through thin and closed objects such as lampshades. Where such an object touches a wall, the wall can glow from a light behind it.
- Up to four lights cast shadows.
