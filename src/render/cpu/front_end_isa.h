#pragma once

// The front end's kernels of front_end_isa.cpp. Include it inside a per-ISA source's level
// namespace, as simd.h is, after kernels.h and isa.h; kernels_isa.cpp exports them through that
// level's table.

void RASTERMINAL_KERNEL_CALL transform_vertices(const FrontFrame &frame, const VertexJob &job) noexcept;
size_t RASTERMINAL_KERNEL_CALL setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept;
