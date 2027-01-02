static const int AREA_GRID_STEP = 4;
static const int AREA_GRID_CENTER = 2;
static const int AREA_FILTER_REACH = 5;

uint2 areaGridSize() { return (frame.size + AREA_GRID_STEP - 1u) / AREA_GRID_STEP; }
uint2 areaPixel(uint2 cell) { return min(cell * AREA_GRID_STEP + AREA_GRID_CENTER, frame.size - 1u); }
float2 areaGridPosition(uint2 pixel) { return (float2(pixel) - AREA_GRID_CENTER) / AREA_GRID_STEP; }
