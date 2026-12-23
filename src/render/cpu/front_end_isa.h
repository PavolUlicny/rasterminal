#pragma once

// The front end's kernels of front_end_isa.cpp. Include it inside a per-ISA source's level
// namespace, as simd.h is, after kernels.h and isa.h; kernels_isa.cpp exports them through that
// level's table.

void transform_triangles(const FrontFrame &frame, SetupJob &job) noexcept;
size_t setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept;
void bin_elements(const FrontFrame &frame, const ElementJob &job) noexcept;
