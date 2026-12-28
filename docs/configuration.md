# Configuration

rasterminal reads a config file at startup. Command-line options override it.

| System | Path |
| --- | --- |
| Linux, BSD | `~/.config/rasterminal/config` |
| macOS | `~/Library/Application Support/rasterminal/config` |
| Windows | `%APPDATA%\rasterminal\config` |

If `XDG_CONFIG_HOME` is an absolute path, the file is `$XDG_CONFIG_HOME/rasterminal/config`, on macOS too. `--config FILE` reads another file and `--no-config` reads none.

Each line is an option without its dashes, or a key binding. Switches take `true` or `false`, and lines that start with `#` are comments.

```ini
style = solid
shadows = true
max-fps = 60

key.screenshot = f12
key.toggle-hud = none
```

A `key.` line replaces all default keys of that action. Repeat the line to give an action several keys, or use `none` to unbind it. `rasterminal --help` shows the action name under each key.

The man page lists the key names and the few options a config file cannot set.
