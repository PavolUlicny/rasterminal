# Configuration

rasterminal reads a config file at startup. Command-line options override it.

| System | Path |
| --- | --- |
| Linux, BSD | `~/.config/rasterminal/config` |
| macOS | `~/Library/Application Support/rasterminal/config` |
| Windows | `%APPDATA%\rasterminal\config` |

On Linux, BSD and macOS, if `XDG_CONFIG_HOME` is an absolute path, the file is `$XDG_CONFIG_HOME/rasterminal/config`. `--config FILE` reads another file and `--no-config` reads none.

Each line is an option without its dashes, or a key binding. Switches take `true` or `false`, and lines that start with `#` are comments.

```ini
style = solid
shadows = true
max-fps = 60

key.screenshot = f12
key.toggle-hud = none
```

A `key.` line replaces all default keys of that action. Repeat the line to give an action several keys, or use `none` to unbind it. `rasterminal --help` shows the action name of each key.

A key is a character, or `tab`, `esc`, `space`, `up`, `down`, `left`, `right`, `pageup`, `pagedown`, `home`, `end`, `insert`, `delete`, `enter`, `backspace` or `f1` to `f12`. Put `ctrl+` or `shift+` in front for a combination. `shift+` works with letters and named keys other than `space`. `ctrl+c`, `ctrl+z` and the mouse cannot be bound.

The file cannot set `help`, `version`, `formats`, `info`, `output`, `bench`, `config` and `no-config`.
