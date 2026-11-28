#include "tests/test.h"
#include "src/import/formats/gltf_validate.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/byte_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "cgltf.h"

namespace
{
    void put_u32_le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFu));
    }

    void put_u16_le(std::vector<uint8_t> &out, uint16_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
    }

    void put_u8(std::vector<uint8_t> &out, uint8_t v)
    {
        out.push_back(v);
    }

    void put_junk(std::vector<uint8_t> &out, size_t count)
    {
        out.insert(out.end(), count, 0xEEu);
    }

    // A GLB whose single buffer is `bin`, written with explicit little-endian fields. Both
    // chunks are padded to 4 bytes as the GLB spec requires: cgltf_validate, which test 7
    // runs, reads indices through aligned pointer casts.
    std::vector<uint8_t> make_glb(std::string json, std::vector<uint8_t> bin)
    {
        while (json.size() % 4 != 0)
        {
            json.push_back(' ');
        }
        while (bin.size() % 4 != 0)
        {
            bin.push_back(0);
        }
        std::vector<uint8_t> out;
        put_u32_le(out, 0x46546C67u);
        put_u32_le(out, 2u);
        put_u32_le(out, 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size()));
        put_u32_le(out, static_cast<uint32_t>(json.size()));
        put_u32_le(out, 0x4E4F534Au);
        out.insert(out.end(), json.begin(), json.end());
        put_u32_le(out, static_cast<uint32_t>(bin.size()));
        put_u32_le(out, 0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }

    // Writes a GLB fixture to a temp file and loads it through Document, so the documents
    // come from a real parse with real bounds.
    class GltfFixture
    {
      public:
        GltfFixture(const std::string &name, const std::string &json, const std::vector<uint8_t> &bin)
            : path_((std::filesystem::temp_directory_path() / ("rasterminal_gltf_validate_" + name + ".glb")).u8string()
              )
        {
            const std::vector<uint8_t> file = make_glb(json, bin);
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(file.data(), 1, file.size(), out);
            const int closed = std::fclose(out);
            if (written != file.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building a GLB fixture");
            }
            ctx_.path = path_;
            ctx_.resources = importer::Resources(path_);
            loaded_ = document_.load(ctx_);
        }
        ~GltfFixture()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        GltfFixture(const GltfFixture &) = delete;
        GltfFixture &operator=(const GltfFixture &) = delete;
        GltfFixture(GltfFixture &&) = delete;
        GltfFixture &operator=(GltfFixture &&) = delete;

        [[nodiscard]] bool loaded() const noexcept { return loaded_; }
        [[nodiscard]] const importer::ImportContext &context() const noexcept { return ctx_; }
        [[nodiscard]] cgltf_data &data() const noexcept { return *document_.data(); }

      private:
        std::string path_;
        importer::ImportContext ctx_;
        importer::gltf::Document document_;
        bool loaded_ = false;
    };

    // One validation case: a GLB to load, and what validate must answer for it.
    struct Case
    {
        const char *name;
        const char *json;
        std::vector<uint8_t> bin;
        bool valid = false;
        const char *message = ""; // the failure validate must return
        void (*mutate)(cgltf_data &data) = nullptr;
    };

    // Loads a case, applies its mutation, and compares validate's answer with the case's
    // expectation: empty for a valid document, otherwise the exact message, which pins
    // which check fired.
    void check_case(const Case &test_case)
    {
        const GltfFixture fixture(test_case.name, test_case.json, test_case.bin);
        if (!fixture.loaded())
        {
            ASSERT_FAIL(std::string("fixture '") + test_case.name + "' did not load: " + fixture.context().error);
        }
        if (test_case.mutate != nullptr)
        {
            test_case.mutate(fixture.data());
        }
        const std::string failure = importer::gltf::validate(fixture.data());
        if (test_case.valid)
        {
            ASSERT_TRUE(failure.empty());
            return;
        }
        if (failure != test_case.message)
        {
            ASSERT_FAIL(std::string(test_case.name) + ": got '" + failure + "'");
        }
    }

    // cgltf's parser refuses a scene whose root another node claims as a child, so no JSON
    // produces this state; the mutation builds it directly.
    void give_scene_root_a_parent(cgltf_data &data)
    {
        data.scenes[0].nodes[0]->parent = &data.nodes[1];
    }

    std::vector<Case> valid_cases()
    {
        std::vector<uint8_t> bin;
        put_junk(bin, 36);
        put_u16_le(bin, 0);
        put_u16_le(bin, 1);
        put_u16_le(bin, 2);
        const char *const json =
            R"({"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],)"
            R"("bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)"
            R"("buffers":[{"byteLength":42}],)"
            R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
            R"("nodes":[{"mesh":0}],)"
            R"("scenes":[{"nodes":[0]}],)"
            R"("scene":0})";
        return { Case{ "valid_triangle", json, std::move(bin), true } };
    }

    std::vector<Case> accessor_cases()
    {
        return {
            Case{ "component_type_invalid",
                  R"({"accessors":[{"componentType":9999,"count":1,"type":"SCALAR"}]})",
                  {},
                  false,
                  "accessor 0: component type is invalid" },
            Case{ "type_invalid",
                  R"({"accessors":[{"componentType":5126,"count":1}]})",
                  {},
                  false,
                  "accessor 0: type is invalid" },
            Case{ "data_past_view",
                  R"({"accessors":[{"bufferView":0,"byteOffset":4,"componentType":5126,"count":2,"type":"VEC3"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":24}],"buffers":[{"byteLength":24}]})",
                  std::vector<uint8_t>(24, 0xEEu), false, "accessor 0: data runs past its buffer view" },
            Case{ "sparse_indices_past_view",
                  R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR",)"
                  R"("sparse":{"count":2,"indices":{"bufferView":0,"componentType":5121},)"
                  R"("values":{"bufferView":1}}}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":8}],)"
                  R"("buffers":[{"byteLength":9}]})",
                  std::vector<uint8_t>(9, 0xEEu), false,
                  "accessor 0: sparse indices or values run past their buffer view" },
            Case{ "sparse_index_type_signed",
                  R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR",)"
                  R"("sparse":{"count":1,"indices":{"bufferView":0,"componentType":5120},)"
                  R"("values":{"bufferView":1}}}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":4}],)"
                  R"("buffers":[{"byteLength":5}]})",
                  std::vector<uint8_t>(5, 0xEEu), false, "accessor 0: sparse indices component type is not unsigned" },
            // The index 2 equals the accessor count, so the scan's bound fails the check.
            Case{ "sparse_index_bound_equal_to_count",
                  R"({"accessors":[{"componentType":5126,"count":2,"type":"SCALAR",)"
                  R"("sparse":{"count":1,"indices":{"bufferView":0,"componentType":5121},)"
                  R"("values":{"bufferView":1}}}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":4}],)"
                  R"("buffers":[{"byteLength":5}]})",
                  []
                  {
                      std::vector<uint8_t> bin;
                      put_u8(bin, 2u);
                      put_junk(bin, 4);
                      return bin;
                  }(),
                  false, "accessor 0: a sparse index is out of range" },
        };
    }

    std::vector<Case> buffer_view_cases()
    {
        // The BIN chunk holds 16 bytes, so the 8-byte buffer loads, but the view reaches
        // byte 12 of it.
        Case view_past_buffer{
            "view_past_buffer",
            R"({"bufferViews":[{"buffer":0,"byteOffset":4,"byteLength":8}],"buffers":[{"byteLength":8}]})",
            std::vector<uint8_t>(16, 0xEEu), false, "buffer view 0: runs past its buffer"
        };
        // The compressed source reaches byte 12 of an 8-byte buffer.
        Case meshopt_source_past_buffer{
            "meshopt_source_past_buffer",
            R"({"bufferViews":[{"buffer":0,"byteLength":4,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":4,"byteLength":8,"byteStride":4,"count":1,"mode":"ATTRIBUTES"}}}],)"
            R"("buffers":[{"byteLength":8}]})",
            std::vector<uint8_t>(8, 0xEEu), false, "buffer view 0: meshopt source runs past its buffer"
        };
        // The view declares byteStride 8, the compression 4.
        Case meshopt_stride_disagrees{
            "meshopt_stride_disagrees",
            R"({"bufferViews":[{"buffer":0,"byteLength":8,"byteStride":8,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":8,"byteStride":4,"count":2,"mode":"INDICES"}}}],)"
            R"("buffers":[{"byteLength":8}]})",
            std::vector<uint8_t>(8, 0xEEu), false, "buffer view 0: meshopt stride disagrees with the view stride"
        };
        // 4 * 2 is 8, not the 12 bytes the view declares.
        Case meshopt_size_not_stride_count{
            "meshopt_size_not_stride_count",
            R"({"bufferViews":[{"buffer":0,"byteLength":12,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":8,"byteStride":4,"count":2,"mode":"INDICES"}}}],)"
            R"("buffers":[{"byteLength":12}]})",
            std::vector<uint8_t>(12, 0xEEu), false, "buffer view 0: size is not stride * count"
        };
        Case meshopt_mode_invalid{
            "meshopt_mode_invalid",
            R"({"bufferViews":[{"buffer":0,"byteLength":4,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":4,"byteStride":4,"count":1,"mode":"BOGUS"}}}],)"
            R"("buffers":[{"byteLength":4}]})",
            std::vector<uint8_t>(4, 0xEEu), false, "buffer view 0: meshopt mode is invalid"
        };
        // ATTRIBUTES strides must be multiples of 4; 6 is not.
        Case meshopt_attributes_stride_unaligned{
            "meshopt_attributes_stride_unaligned",
            R"({"bufferViews":[{"buffer":0,"byteLength":6,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":6,"byteStride":6,"count":1,"mode":"ATTRIBUTES"}}}],)"
            R"("buffers":[{"byteLength":6}]})",
            std::vector<uint8_t>(6, 0xEEu), false,
            "buffer view 0: meshopt attributes stride must be a multiple of 4 and at most 256"
        };
        // 260 is a multiple of 4 but above the 256-byte limit.
        Case meshopt_attributes_stride_too_large{
            "meshopt_attributes_stride_too_large",
            R"({"bufferViews":[{"buffer":0,"byteLength":260,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":1,"byteStride":260,"count":1,"mode":"ATTRIBUTES"}}}],)"
            R"("buffers":[{"byteLength":260}]})",
            std::vector<uint8_t>(260, 0xEEu), false,
            "buffer view 0: meshopt attributes stride must be a multiple of 4 and at most 256"
        };
        // Four triangles-worth of indices in TRIANGLES mode: 4 is not a multiple of 3.
        Case meshopt_triangles_count{
            "meshopt_triangles_count_not_multiple_of_3",
            R"({"bufferViews":[{"buffer":0,"byteLength":8,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":2,"byteStride":2,"count":4,"mode":"TRIANGLES"}}}],)"
            R"("buffers":[{"byteLength":8}]})",
            std::vector<uint8_t>(8, 0xEEu), false, "buffer view 0: meshopt triangles count is not a multiple of 3"
        };
        Case meshopt_indices_stride{
            "meshopt_indices_stride_not_2_or_4",
            R"({"bufferViews":[{"buffer":0,"byteLength":6,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":2,"byteStride":3,"count":2,"mode":"INDICES"}}}],)"
            R"("buffers":[{"byteLength":6}]})",
            std::vector<uint8_t>(6, 0xEEu), false, "buffer view 0: meshopt indices stride must be 2 or 4"
        };
        // INDICES mode accepts only the NONE filter.
        Case meshopt_indices_with_filter{
            "meshopt_indices_with_filter",
            R"({"bufferViews":[{"buffer":0,"byteLength":6,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":2,"byteStride":2,"count":3,"mode":"INDICES",)"
            R"("filter":"EXPONENTIAL"}}}],)"
            R"("buffers":[{"byteLength":6}]})",
            std::vector<uint8_t>(6, 0xEEu), false, "buffer view 0: meshopt indices do not accept a filter"
        };
        // The three filter strides: 12 is a valid ATTRIBUTES stride but wrong for each
        // filter, which wants 4 or 8 (8 only for QUATERNION).
        Case meshopt_octahedral_stride{
            "meshopt_octahedral_stride",
            R"({"bufferViews":[{"buffer":0,"byteLength":12,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":1,"byteStride":12,"count":1,"mode":"ATTRIBUTES",)"
            R"("filter":"OCTAHEDRAL"}}}],)"
            R"("buffers":[{"byteLength":12}]})",
            std::vector<uint8_t>(12, 0xEEu), false, "buffer view 0: meshopt octahedral filter stride must be 4 or 8"
        };
        Case meshopt_quaternion_stride{
            "meshopt_quaternion_stride",
            R"({"bufferViews":[{"buffer":0,"byteLength":12,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":1,"byteStride":12,"count":1,"mode":"ATTRIBUTES",)"
            R"("filter":"QUATERNION"}}}],)"
            R"("buffers":[{"byteLength":12}]})",
            std::vector<uint8_t>(12, 0xEEu), false, "buffer view 0: meshopt quaternion filter stride must be 8"
        };
        Case meshopt_color_stride{
            "meshopt_color_stride",
            R"({"bufferViews":[{"buffer":0,"byteLength":12,"extensions":{"EXT_meshopt_compression":)"
            R"({"buffer":0,"byteOffset":0,"byteLength":1,"byteStride":12,"count":1,"mode":"ATTRIBUTES",)"
            R"("filter":"COLOR"}}}],)"
            R"("buffers":[{"byteLength":12}]})",
            std::vector<uint8_t>(12, 0xEEu), false, "buffer view 0: meshopt color filter stride must be 4 or 8"
        };
        return {
            std::move(view_past_buffer),
            std::move(meshopt_source_past_buffer),
            std::move(meshopt_stride_disagrees),
            std::move(meshopt_size_not_stride_count),
            std::move(meshopt_mode_invalid),
            std::move(meshopt_attributes_stride_unaligned),
            std::move(meshopt_attributes_stride_too_large),
            std::move(meshopt_triangles_count),
            std::move(meshopt_indices_stride),
            std::move(meshopt_indices_with_filter),
            std::move(meshopt_octahedral_stride),
            std::move(meshopt_quaternion_stride),
            std::move(meshopt_color_stride),
        };
    }

    std::vector<Case> mesh_cases()
    {
        return {
            // weights_count 2 against one morph target.
            Case{ "mesh_weights_vs_targets",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"weights":[0.5,0.5],"primitives":[{"attributes":{"POSITION":0},)"
                  R"("targets":[{"POSITION":0}]}]}]})",
                  {},
                  false,
                  "mesh 0: weights do not match its targets count" },
            // Two target names against one morph target.
            Case{ "mesh_target_names_vs_targets",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"extras":{"targetNames":["a","b"]},"primitives":[{"attributes":{"POSITION":0},)"
                  R"("targets":[{"POSITION":0}]}]}]})",
                  {},
                  false,
                  "mesh 0: target names do not match its targets count" },
            Case{ "primitive_type_invalid",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"mode":99,"attributes":{"POSITION":0}}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: type is invalid" },
            // Primitive 1 carries two targets, primitive 0 one.
            Case{ "primitive_target_counts_differ",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":0}]},)"
                  R"({"attributes":{"POSITION":0},"targets":[{"POSITION":0},{"POSITION":0}]}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 1: targets count disagrees with primitive 0" },
            Case{ "primitive_no_attributes",
                  R"({"meshes":[{"primitives":[{"attributes":{}}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: has no attributes" },
            Case{ "primitive_first_attribute_count_zero",
                  R"({"accessors":[{"componentType":5126,"count":0,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: first attribute count is zero" },
            // NORMAL has 2 elements while POSITION, the first attribute, has 3.
            Case{ "primitive_attribute_counts_differ",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"componentType":5126,"count":2,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: attribute counts disagree" },
            Case{ "primitive_target_attribute_counts_differ",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"componentType":5126,"count":2,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: target attribute counts disagree" },
            Case{ "primitive_indices_component_type_float",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"componentType":5126,"count":3,"type":"SCALAR"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: indices component type is not unsigned" },
            Case{ "primitive_indices_not_scalar",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"componentType":5123,"count":3,"type":"VEC2"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: indices are not SCALAR" },
            // The index accessor's stride comes from the view's byteStride 4, not the 2-byte
            // component size.
            Case{ "primitive_indices_stride_not_component_size",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"bufferView":0,"componentType":5123,"count":3,"type":"SCALAR"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":12,"byteStride":4}],)"
                  R"("buffers":[{"byteLength":12}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})",
                  std::vector<uint8_t>(12, 0xEEu), false,
                  "mesh 0 primitive 0: indices stride is not the component size" },
            // Index 3 points at a fourth vertex; POSITION has 3.
            Case{ "primitive_index_bound_16_bit",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"bufferView":0,"componentType":5123,"count":3,"type":"SCALAR"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":6}],)"
                  R"("buffers":[{"byteLength":6}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})",
                  []
                  {
                      std::vector<uint8_t> bin;
                      put_u16_le(bin, 0);
                      put_u16_le(bin, 1);
                      put_u16_le(bin, 3);
                      return bin;
                  }(),
                  false, "mesh 0 primitive 0: an index is past the vertex count" },
            Case{ "primitive_index_bound_32_bit",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"},)"
                  R"({"bufferView":0,"componentType":5125,"count":3,"type":"SCALAR"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":12}],)"
                  R"("buffers":[{"byteLength":12}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})",
                  []
                  {
                      std::vector<uint8_t> bin;
                      put_u32_le(bin, 0);
                      put_u32_le(bin, 1);
                      put_u32_le(bin, 4);
                      return bin;
                  }(),
                  false, "mesh 0 primitive 0: an index is past the vertex count" },
            // The mapping names variant 1, but the document declares one variant, index 0.
            Case{ "primitive_mapping_variant_out_of_range",
                  R"({"extensions":{"KHR_materials_variants":{"variants":[{"name":"Red"}]}},)"
                  R"("materials":[{}],)"
                  R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},)"
                  R"("extensions":{"KHR_materials_variants":{"mappings":[{"material":0,"variants":[1]}]}}}]}]})",
                  {},
                  false,
                  "mesh 0 primitive 0: material mapping variant is out of range" },
        };
    }

    std::vector<Case> node_cases()
    {
        return {
            Case{ "node_weights_vs_mesh_targets",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                  R"("nodes":[{"mesh":0,"weights":[1,2]}]})",
                  {},
                  false,
                  "node 0: weights do not match its mesh targets count" },
            Case{ "gpu_instancing_without_mesh",
                  R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR"}],)"
                  R"("nodes":[{"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"_ID":0}}}}]})",
                  {},
                  false,
                  "node 0: GPU instancing has no mesh" },
            Case{ "gpu_instancing_no_attributes",
                  R"({"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                  R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{}}}}]})",
                  {},
                  false,
                  "node 0: GPU instancing has no attributes" },
            // _ID has 4 instances, _OTHER 2.
            Case{ "gpu_instancing_counts_differ",
                  R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR"},)"
                  R"({"componentType":5126,"count":2,"type":"SCALAR"}],)"
                  R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                  R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":)"
                  R"({"attributes":{"_ID":0,"_OTHER":1}}}}]})",
                  {},
                  false,
                  "node 0: GPU instancing attribute counts disagree" },
            // Node 0 lists itself as a child, so it is its own parent.
            Case{ "node_is_own_ancestor", R"({"nodes":[{"children":[0]}]})", {}, false, "node 0: is its own ancestor" },
        };
    }

    std::vector<Case> scene_animation_cases()
    {
        return {
            // cgltf's parser refuses a scene that lists another node's child as a root, so
            // the parent is attached by mutation after the load.
            Case{ "scene_root_has_parent",
                  R"({"nodes":[{},{}],"scenes":[{"nodes":[0]}],"scene":0})",
                  {},
                  false,
                  "scene 0: root node has a parent",
                  give_scene_root_a_parent },
            Case{ "animation_weights_without_mesh",
                  R"({"accessors":[{"componentType":5126,"count":2,"type":"SCALAR"},)"
                  R"({"componentType":5126,"count":2,"type":"SCALAR"}],)"
                  R"("animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"weights"}}],)"
                  R"("samplers":[{"input":0,"output":1}]}],)"
                  R"("nodes":[{}]})",
                  {},
                  false,
                  "animation 0 channel 0: targets weights on a node without a mesh" },
            // Input has 2 keys, output 3 values.
            Case{ "animation_sampler_counts_disagree",
                  R"({"accessors":[{"componentType":5126,"count":2,"type":"SCALAR"},)"
                  R"({"componentType":5126,"count":3,"type":"SCALAR"}],)"
                  R"("animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],)"
                  R"("samplers":[{"input":0,"output":1}]}],)"
                  R"("nodes":[{}]})",
                  {},
                  false,
                  "animation 0 channel 0: sampler input and output counts disagree" },
            // CUBICSPLINE triples the output a key needs: 1 * 1 * 3 != 2.
            Case{ "animation_cubic_sampler_counts_disagree",
                  R"({"accessors":[{"componentType":5126,"count":1,"type":"SCALAR"},)"
                  R"({"componentType":5126,"count":2,"type":"VEC3"}],)"
                  R"("animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],)"
                  R"("samplers":[{"input":0,"output":1,"interpolation":"CUBICSPLINE"}]}],)"
                  R"("nodes":[{}]})",
                  {},
                  false,
                  "animation 0 channel 0: sampler input and output counts disagree" },
            Case{ "variant_without_name",
                  R"({"extensions":{"KHR_materials_variants":{"variants":[{}]}}})",
                  {},
                  false,
                  "variant 0: has no name" },
        };
    }

    // These leave the checked path on purpose; cgltf wraps or reads out of bounds on them,
    // so test 7 must not compare the two validators here.
    std::vector<Case> overflow_cases()
    {
        // byteStride 2^31 * (count - 1) = 2^32 wraps to 0 in a 32-bit size_t, so cgltf's
        // unchecked requirement shrinks to 4 bytes and would accept; the checked product
        // rejects on every host (on a 64-bit host the plain sum already exceeds the view).
        Case stride_overflow{ "stride_overflows_32_bit",
                              R"({"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"SCALAR"}],)"
                              R"("bufferViews":[{"buffer":0,"byteLength":8,"byteStride":2147483648}],)"
                              R"("buffers":[{"byteLength":8}]})",
                              std::vector<uint8_t>(8, 0xEEu), false, "accessor 0: data runs past its buffer view" };
        // The sparse indices view sits at byte 8 of an 8-byte buffer; the scan gate rejects
        // before a single index byte is read, so nothing reads past the buffer.
        Case sparse_view_past_buffer{ "sparse_indices_run_past_buffer",
                                      R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR",)"
                                      R"("sparse":{"count":1,"indices":{"bufferView":0,"componentType":5121},)"
                                      R"("values":{"bufferView":1}}}],)"
                                      R"("bufferViews":[{"buffer":0,"byteOffset":8,"byteLength":4},)"
                                      R"({"buffer":0,"byteOffset":12,"byteLength":4}],)"
                                      R"("buffers":[{"byteLength":8}]})",
                                      std::vector<uint8_t>(8, 0xEEu), false,
                                      "accessor 0: sparse indices run past their buffer" };
        return {
            std::move(stride_overflow),
            // count 0 needs only offset <= view size: 4 is inside, 12 is not.
            Case{ "zero_count_offset_inside_view",
                  R"({"accessors":[{"bufferView":0,"byteOffset":4,"componentType":5126,"count":0,"type":"SCALAR"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":8}],"buffers":[{"byteLength":8}]})",
                  std::vector<uint8_t>(8, 0xEEu), true },
            Case{ "zero_count_offset_past_view",
                  R"({"accessors":[{"bufferView":0,"byteOffset":12,"componentType":5126,"count":0,"type":"SCALAR"}],)"
                  R"("bufferViews":[{"buffer":0,"byteLength":8}],"buffers":[{"byteLength":8}]})",
                  std::vector<uint8_t>(8, 0xEEu), false, "accessor 0: data runs past its buffer view" },
            std::move(sparse_view_past_buffer),
        };
    }

    std::vector<Case> all_cases()
    {
        std::vector<Case> cases = valid_cases();
        std::vector<Case> more = accessor_cases();
        cases.insert(cases.end(), more.begin(), more.end());
        more = buffer_view_cases();
        cases.insert(cases.end(), more.begin(), more.end());
        more = mesh_cases();
        cases.insert(cases.end(), more.begin(), more.end());
        more = node_cases();
        cases.insert(cases.end(), more.begin(), more.end());
        more = scene_animation_cases();
        cases.insert(cases.end(), more.begin(), more.end());
        return cases;
    }
} // namespace

TEST(gltf_validate, valid_document_passes)
{
    for (const Case &test_case : valid_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, accessor_checks)
{
    for (const Case &test_case : accessor_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, buffer_view_checks)
{
    for (const Case &test_case : buffer_view_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, mesh_checks)
{
    for (const Case &test_case : mesh_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, node_checks)
{
    for (const Case &test_case : node_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, scene_and_animation_checks)
{
    for (const Case &test_case : scene_animation_cases())
    {
        check_case(test_case);
    }
}

TEST(gltf_validate, agrees_with_cgltf_on_little_endian_hosts)
{
    if (importer::HOST_ORDER != importer::ByteOrder::Little)
    {
        // cgltf_validate reads index values in host order, so it only agrees with this
        // port where host order is little-endian.
        return;
    }
    for (const Case &test_case : all_cases())
    {
        const GltfFixture fixture(test_case.name, test_case.json, test_case.bin);
        ASSERT_TRUE(fixture.loaded());
        if (test_case.mutate != nullptr)
        {
            test_case.mutate(fixture.data());
        }
        const std::string failure = importer::gltf::validate(fixture.data());
        ASSERT_EQ(failure.empty(), cgltf_validate(&fixture.data()) == cgltf_result_success);
    }
}

TEST(gltf_validate, overflow_is_rejected_where_cgltf_would_wrap)
{
    for (const Case &test_case : overflow_cases())
    {
        check_case(test_case);
    }
}
