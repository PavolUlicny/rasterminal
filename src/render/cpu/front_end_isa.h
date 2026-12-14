#pragma once

// The front end's kernels of front_end_isa.cpp. Include it inside a per-ISA source's level
// namespace, as simd.h is, after kernels.h and isa.h; kernels_isa.cpp exports them through that
// level's table.

void RASTERMINAL_KERNEL_CALL transform_triangles(const FrontFrame &frame, SetupJob &job) noexcept;
size_t RASTERMINAL_KERNEL_CALL setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept;
void RASTERMINAL_KERNEL_CALL bin_elements(const FrontFrame &frame, const ElementJob &job) noexcept;
