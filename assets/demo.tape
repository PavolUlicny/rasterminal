# Records the frames of assets/demo.gif. Run from the repository root with BOOMBOX set to the path
# of BoomBox.glb; assets/README.md has the full commands.

Output "build/demo/frames/"
Set FontSize 9
Set Width 960
Set Height 600
Set Padding 0
Set Framerate 12
# vhs's terminal reports only 256 colors through TERM.
Env COLORTERM "truecolor"

Hide
Type `./build/rasterminal --no-config --spin --zoom 1.4 --pitch -15 "$BOOMBOX"`
Enter
Sleep 4s
Show
Sleep 3s
# Ground shadow catcher, then shadows.
Type "gs"
Sleep 3s
# Solid style.
Type "m"
Sleep 3s
# Back to PBR, then the normals inspection view.
Type "M"
Type "ii"
Sleep 3s
Hide
Type "q"
