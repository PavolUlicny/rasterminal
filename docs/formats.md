# File formats

`rasterminal --formats` prints every extension.

## Models

| Format | What it reads |
| --- | --- |
| glTF 2.0, GLB | PBR materials, textures, vertex colors, cameras, lights, animation, skins, morph targets, material variants, points, lines |
| FBX, binary and ASCII | Node hierarchy, Phong and PBR materials, embedded textures, cameras, lights, animation (also of lights, cameras and visibility), skins, blend shapes |
| OBJ, MTL | Polygons, smoothing groups, Phong and PBR materials with their maps |
| PLY, ASCII and binary | Polygons, triangle strips, points, vertex and face colors, MeshLab textures |
| STL, ASCII and binary | Triangles, VisCAM/SolidView and Materialise Magics colors |
| OFF, ASCII | Polygons, points, lines, vertex and face colors |
| Collada, 3DS, Blender, X3D, 3MF, IFC2x3, LightWave and more | Geometry, transforms, common materials and textures, cameras, lights, animation |

rasterminal has its own loaders for every row but the last, which goes through [Assimp](https://github.com/assimp/assimp). FBX parsing uses [ufbx](https://github.com/ufbx/ufbx) and glTF parsing [cgltf](https://github.com/jkuhlmann/cgltf).

IFC4 and CAD STEP files do not load. `.step` and `.stp` work only for IFC2x3 data.

A file with broken geometry fails with an error instead of loading in part. A missing or broken texture or a broken animation prints a note, and the model still loads.

## glTF extensions

| Area | Extensions |
| --- | --- |
| Geometry | `KHR_draco_mesh_compression`, `KHR_meshopt_compression`, `EXT_meshopt_compression`, `KHR_mesh_quantization`, `EXT_mesh_gpu_instancing`, `KHR_node_visibility`, `MSFT_lod` |
| Textures | `KHR_texture_basisu`, `KHR_texture_transform`, `EXT_texture_webp`, `MSFT_texture_dds` |
| Materials | `KHR_materials_anisotropy`, `KHR_materials_clearcoat`, `KHR_materials_diffuse_transmission`, `KHR_materials_dispersion`, `KHR_materials_emissive_strength`, `KHR_materials_ior`, `KHR_materials_iridescence`, `KHR_materials_pbrSpecularGlossiness`, `KHR_materials_sheen`, `KHR_materials_specular`, `KHR_materials_transmission`, `KHR_materials_unlit`, `KHR_materials_variants`, `KHR_materials_volume` |
| Lights | `KHR_lights_punctual`, `EXT_lights_image_based` |
| Animation | `KHR_animation_pointer`, for node transforms and visibility, morph weights, materials, texture transforms, lights and cameras |

- `MSFT_lod` switches levels by size on screen when the file has `MSFT_screencoverage`. Otherwise it draws the most detailed level.
- `KHR_gaussian_splatting` draws as plain points.
- Other extensions are ignored, unless the file lists them as required. Then it does not load.

## Textures and environments

rasterminal detects images by content, not extension, and reads the same types for every model format and for `--environment`:

PNG, JPEG, BMP, TGA, GIF, PSD, Softimage PIC, Radiance HDR, OpenEXR, binary PGM and PPM, KTX2, WebP and DDS.

GIF uses the first frame. KTX2 must hold Basis Universal data, and not HDR. Animated WebP, and cube maps and arrays in DDS or KTX2, are not supported.

An environment is an equirectangular image. HDR and OpenEXR give the best light.
