// A disc widens the GGX lobe by its apparent angular radius. Keep the
// authored roughness for a point source and for rays leaving the surface.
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
