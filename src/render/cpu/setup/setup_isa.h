#pragma once

// The kernels of setup_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/front.h

void transform_triangles(const FrontFrame &frame, SetupJob &job) noexcept;
size_t setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept;
void bin_elements(const FrontFrame &frame, const ElementJob &job) noexcept;
