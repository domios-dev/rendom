// A small C ABI for the pinned MIT xatlas sources under vendor/xatlas.
#include "xatlas.h"
#include <cstdint>

extern "C" xatlas::Atlas* model_atlas(const float* places, const float* normals,
    uint32_t vertices, const uint32_t* indices, uint32_t count, const uint32_t* materials,
    uint32_t size, uint32_t padding, float normal_dev, float normal_seam, float max_cost,
    float roundness, float straightness, float max_chart_area, uint32_t* info)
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
    // Allow xatlas to merge adjacent curved triangles by angle rather than
    // cutting a seam along every smooth normal step (>1000 forces hard splits).
    charts.normalDeviationWeight = normal_dev;
    charts.normalSeamWeight = normal_seam;
    charts.maxCost = max_cost;
    charts.roundnessWeight = roundness;
    charts.straightnessWeight = straightness;
    charts.maxChartArea = max_chart_area;
    charts.maxIterations = 2;
    charts.fixWinding = false;
    xatlas::ComputeCharts(atlas, charts);

    xatlas::PackOptions pack;
    pack.resolution = size;
    pack.padding = padding;
    xatlas::PackCharts(atlas, pack);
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

extern "C" xatlas::Atlas* model_atlas_repack_uvs(const float* uvs, uint32_t vertices,
    const uint32_t* indices, uint32_t count, const uint32_t* chart_ids,
    uint32_t size, uint32_t padding, uint32_t* info)
{
    auto* atlas = xatlas::Create();
    xatlas::UvMeshDecl mesh;
    mesh.vertexUvData = uvs;
    mesh.vertexStride = 2 * sizeof(float);
    mesh.vertexCount = vertices;
    mesh.indexData = indices;
    mesh.indexCount = count;
    mesh.indexFormat = xatlas::IndexFormat::UInt32;
    mesh.faceMaterialData = chart_ids;
    if (xatlas::AddUvMesh(atlas, mesh) != xatlas::AddMeshError::Success) {
        xatlas::Destroy(atlas);
        return nullptr;
    }
    xatlas::ComputeCharts(atlas);
    xatlas::PackOptions pack;
    pack.resolution = size;
    pack.padding = padding;
    xatlas::PackCharts(atlas, pack);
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
