#include "tests/test.h"
#include "src/app/terminal/bench.h"

#include <string>
#include <vector>

TEST(bench, summary_median_p95_and_max)
{
    std::vector<double> samples;
    for (int i = 100; i >= 1; --i)
    {
        samples.push_back(i);
    }
    app::Summary s = app::summarize(samples);
    ASSERT_EQ(s.median, 50.5);
    ASSERT_EQ(s.p95, 95.0);
    ASSERT_EQ(s.max, 100.0);

    // Nearest rank: with 20 samples the 19th is the first with 95% at or below it.
    s = app::summarize(std::vector<double>{ 5, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 });
    ASSERT_EQ(s.median, 10.5);
    ASSERT_EQ(s.p95, 19.0);

    s = app::summarize(std::vector<double>{ 3.0 });
    ASSERT_EQ(s.median, 3.0);
    ASSERT_EQ(s.p95, 3.0);
    ASSERT_EQ(s.max, 3.0);

    s = app::summarize({});
    ASSERT_EQ(s.max, 0.0);
}

TEST(bench, json_strings_escape_quotes_and_controls)
{
    ASSERT_TRUE(app::json_string("NVIDIA \"RTX\" \\ 4060\n") == "\"NVIDIA \\\"RTX\\\" \\\\ 4060\\u000a\"");
    ASSERT_TRUE(app::json_string("llvmpipe (LLVM 19.1.1, 256 bits)") == "\"llvmpipe (LLVM 19.1.1, 256 bits)\"");
}
