// A small C ABI for the pinned MIT xatlas sources under vendor/xatlas.
#include "xatlas.h"
#include <cstdint>

extern "C" xatlas::Atlas* model_atlas(const float* places, const float* normals,
    uint32_t vertices, const uint32_t* indices, uint32_t count, const uint32_t* materials,
    uint32_t size, uint32_t padding, uint32_t* info)
{
    auto* atlas = xatlas::Create();
    xatlas::MeshDecl mesh;
    mesh.vertexPositionData = places;
    mesh.vertexPositionStride = 3 * sizeof(float);
    mesh.vertexNormalData = normals;
    mesh.vertexNormalStride = 3 * sizeof(float);
    mesh.vertexCount = vertices;
    mesh.indexData = indices;
    mesh.indexCount = count;
    mesh.indexFormat = xatlas::IndexFormat::UInt32;
    mesh.faceMaterialData = materials;
    if (xatlas::AddMesh(atlas, mesh, 1) != xatlas::AddMeshError::Success) {
        xatlas::Destroy(atlas);
        return nullptr;
    }
    xatlas::ChartOptions charts;
    charts.normalSeamWeight = 1001.0f;
    charts.fixWinding = true;
    xatlas::PackOptions pack;
    pack.resolution = size;
    pack.padding = padding;
    xatlas::Generate(atlas, charts, pack);
    if (atlas->meshCount != 1 || atlas->atlasCount != 1 || atlas->meshes[0].indexCount != count
        || !atlas->width || !atlas->height) {
        xatlas::Destroy(atlas);
        return nullptr;
    }
    info[0] = atlas->width;
    info[1] = atlas->height;
    info[2] = atlas->meshes[0].vertexCount;
    info[3] = atlas->chartCount;
    return atlas;
}

extern "C" void model_atlas_copy(xatlas::Atlas* atlas, uint32_t* indices,
    uint32_t* source, float* uv, int32_t* chart)
{
    const auto& mesh = atlas->meshes[0];
    for (uint32_t i = 0; i < mesh.indexCount; ++i) {
        indices[i] = mesh.indexArray[i];
    }
    for (uint32_t i = 0; i < mesh.vertexCount; ++i) {
        const auto& vertex = mesh.vertexArray[i];
        source[i] = vertex.xref;
        uv[2 * i] = vertex.uv[0];
        uv[2 * i + 1] = vertex.uv[1];
        chart[i] = vertex.chartIndex;
    }
    xatlas::Destroy(atlas);
}
