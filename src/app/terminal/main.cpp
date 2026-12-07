#include "src/version.h"

#include <cstdio>
#include <cstring>

// The viewer is being rewritten. Until the app module lands, the binary answers --version so the
// release smoke test has something to run, and refuses everything else.
// The standard fixes main's signature, so argv cannot become const.
// cppcheck-suppress constParameter
int main(int argc, char *argv[])
{
    if (argc == 2 && (std::strcmp(argv[1], "--version") == 0 || std::strcmp(argv[1], "-V") == 0))
    {
        std::printf("rasterminal %s\n", RASTERMINAL_VERSION);
        return 0;
    }
    std::fputs("rasterminal: not implemented\n", stderr);
    return 1;
}
