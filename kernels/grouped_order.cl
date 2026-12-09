// Remap the row-major workgroup grid to column-major order within row bands.
// The last band uses its actual height, so every output tile occurs once.
static inline size_t grouped_id(uint dim) {
    const size_t linear = get_group_id(1) * GRID_X + get_group_id(0);
    const size_t first_row = (linear / ((size_t)GRID_X * ROW_GROUP)) * ROW_GROUP;
    const size_t height = min((size_t)ROW_GROUP, GRID_Y - first_row);
    const size_t offset = linear - first_row * GRID_X;
    return dim == 0 ? offset / height : first_row + offset % height;
}
#define get_group_id(dim) grouped_id(dim)
