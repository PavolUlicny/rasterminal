# Contributing

> [!IMPORTANT]
> I don't recommend contributing code right now. The code is changing substantially, so a pull request may no longer fit by the time I review it. Bug reports and ideas are welcome.

Report bugs and suggest features through the [issue forms](https://github.com/PavolUlicny/rasterminal/issues/new/choose). Before you start on anything larger than a small fix, open an issue so we can agree on the design.

## Setup

```sh
cmake -B build
cmake --build build -j 8                  # the program
cmake --build build --target check -j 8   # the program and all tests
```

Always give `-j` a number. Without one, Make starts an unlimited number of compilers.

- [Building](docs/building.md) covers other platforms and options.
- [Architecture](docs/architecture.md) explains the modules and where new code goes.
- [Testing](docs/testing.md) covers GPU validation, parity and sanitizers.

clangd works without setup once `build` exists. If you generate a `compile_commands.json`, keep it current, because clangd prefers it.

## Rules

- A rendering feature goes into the CPU and the GPU backend together, with a parity test.
- Fix the cause. Do not leave workarounds, aliases or dead code behind.
- Do not edit vendored sources. [vendor/README.md](vendor/README.md) explains how to update a library.
- Comment only what the code cannot say, such as units, ordering or a format quirk.
- Includes start at the repository root, as in `#include "src/render/backend.h"`.
- Tests go in `tests/<module>/`.
- User-facing behavior belongs in the README, `docs/`, the man page and `--help`. Implementation details belong next to the code. State each fact in one place.

The code may use GNU attributes and builtins, since every supported compiler has them.

## Before a pull request

Format the C++ and Objective-C++ files you changed with clang-format 18, and check any Markdown:

```sh
pip install clang-format==18.1.3
clang-format -i path/to/changed.cpp
git ls-files -z '*.md' ':!:vendor/*/**' | xargs -0 npx --yes markdownlint-cli@0.50.0
```

CI also runs clang-tidy, cppcheck, sanitizers, 32-bit builds, `tools/check_layers.py` and linters for the scripts and workflows. Every job must pass.

Write one-line [conventional commits](https://www.conventionalcommits.org), such as `fix(stl): reject truncated binary headers`. Add changes that users notice to `CHANGELOG.md` under `## [Unreleased]`. Open the pull request against `main`.

By contributing, you agree to license your work under the [MIT license](LICENSE).
