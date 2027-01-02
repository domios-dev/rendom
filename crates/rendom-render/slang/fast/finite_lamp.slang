// Approximate a disc at a reflected hit by widening the GGX lobe by
// its apparent angular radius. Directions leaving the surface keep
// the authored roughness.
Skin finiteLampSkin(Skin material, float radius, float distance)
{
    float angle = asin(saturate(radius / max(distance, 1e-4)));
    if (angle > 0.0 && any(material.mirror > 0.0))
    {
        float alpha = material.roughness * material.roughness;
        material.roughness = sqrt(min(1.0, length(float2(alpha, angle))));
    }
    return material;
}
