#pragma once

// Model texts that the Assimp loader's tests share with those of its scans and prechecks.

namespace assimp_models
{
    // Assimp packs AMF's three grayscale texture channels as one raw "rgba8880" buffer.
    inline constexpr const char *kAmfTexturedTriangle = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <texture id="rt" width="1" height="1" depth="1" type="grayscale">/w==</texture>
  <texture id="gt" width="1" height="1" depth="1" type="grayscale">gA==</texture>
  <texture id="bt" width="1" height="1" depth="1" type="grayscale">AA==</texture>
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3>
        <texmap rtexid="rt" gtexid="gt" btexid="bt">
          <utex1>0</utex1><utex2>1</utex2><utex3>0</utex3>
          <vtex1>0</vtex1><vtex2>0</vtex2><vtex3>1</vtex3>
        </texmap>
      </triangle>
    </volume>
  </mesh></object>
</amf>)";

    inline constexpr const char *kMd5MeshTriangle = "MD5Version 10\n"
                                                    "commandline \"\"\n\n"
                                                    "numJoints 1\n"
                                                    "numMeshes 1\n\n"
                                                    "joints {\n"
                                                    "\t\"origin\"\t-1 ( 0 0 0 ) ( 0 0 0 )\n"
                                                    "}\n\n"
                                                    "mesh {\n"
                                                    "\tshader \"rast_assimp_absent_texture\"\n\n"
                                                    "\tnumverts 3\n"
                                                    "\tvert 0 ( 0.0 0.0 ) 0 1 0\n"
                                                    "\tvert 1 ( 1.0 0.0 ) 1 1 0\n"
                                                    "\tvert 2 ( 0.0 1.0 ) 2 1 0\n\n"
                                                    "\tnumtris 1\n"
                                                    "\ttri 0 0 1 2\n\n"
                                                    "\tnumweights 3\n"
                                                    "\tweight 0 0 1 ( 0 0 0 )\n"
                                                    "\tweight 1 0 1 ( 1 0 0 )\n"
                                                    "\tweight 2 0 1 ( 0 1 0 )\n"
                                                    "}\n";

    // Its up metric is Z, which is also OpenGEX's default. Assimp drops the metric and converts
    // nothing.
    inline constexpr const char *kOgexZupTriangle = R"(Metric (key = "distance") {float {1}}
Metric (key = "angle") {float {1}}
Metric (key = "time") {float {1}}
Metric (key = "up") {string {"z"}}

GeometryNode $node1
{
	Name {string {"Tri"}}
	ObjectRef {ref {$geometry1}}
	MaterialRef {ref {$material1}}

	Transform
	{
		float[16]
		{
			{0x3F800000, 0x00000000, 0x00000000, 0x00000000,
			 0x00000000, 0x3F800000, 0x00000000, 0x00000000,
			 0x00000000, 0x00000000, 0x3F800000, 0x00000000,
			 0xBEF33B00, 0x411804DE, 0x00000000, 0x3F800000}
		}
	}
}

GeometryObject $geometry1
{
	Mesh (primitive = "triangles")
	{
		VertexArray (attrib = "position")
		{
			float[3]
			{
				{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}
			}
		}

		IndexArray
		{
			unsigned_int32[3]
			{
				{0, 1, 2}
			}
		}
	}
}

Material $material1
{
	Name {string {"mat"}}
	Color (attrib = "diffuse") {float[3] {{1.0, 1.0, 1.0}}}
}
)";
} // namespace assimp_models
