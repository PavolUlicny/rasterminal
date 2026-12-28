# Reference images

The CPU backend's images of the parity scenes and variants at the AVX2 level, one PNG per scene,
camera and variant (`<scene>[.cam<i>][.<variant>].png`), rendered at 320 by 240 with
`--max-anisotropy 1` as every parity render is. `tools/parity.py` compares each run's CPU images
with them under the reference limits, and with `--update-references` replaces the images that no
longer pass, whose diff is then reviewed by eye. That needs a portable Release build on a CPU that
runs the AVX2 level, and any other build is refused.

A scene or variant without a reference fails the run.

## Credits and licenses

The images show models from the Khronos [glTF Sample
Assets](https://github.com/KhronosGroup/glTF-Sample-Assets), at the commit
[`tests/scenes/manifest.txt`](../scenes/manifest.txt) pins. The camera, lighting and image size are
ours. A sample model not listed here is CC0 1.0, and the scenes in `tests/fixtures/` are our own.

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode):

- AlphaBlendModeTest, ClearCoatTest, EmissiveStrengthTest, MetalRoughSpheres, NegativeScaleTest,
  NormalTangentMirrorTest, SpecularTest, TextureSettingsTest, UnlitTest, VertexColorTest:
  Ed Mackey, Analytical Graphics, Inc.
- DiffuseTransmissionTest: Eric Chadwick, Darmstadt Graphics Group GmbH (2025)
- Fox: tomkranis (2014, rigging and animation), @AsoboStudio and @scurest (2017, conversion to
  glTF); the model itself is CC0
- LightsPunctualLamp: DGG (2021)
- MaterialsVariantsShoe: Shopify (2021)
- MorphPrimitivesTest: ft-lab (2018), Frank Galligan (2020, Draco compression)
- MultiUVTest: Hilo 3D (2017)
- OrientationTest: Khronos (2017), owner unknown
- RecursiveSkeletons: Cesium (2017)
- SpecGlossVsMetalRough: Microsoft (2017)

The Khronos and glTF logos are trademarks of The Khronos Group Inc.
