use image_processors::transforms::geometry_texture::sparse::{marching_cubes, CORNERS, EDGES};

#[test]
fn all_cube_cases_cover_exactly_the_crossing_edges() {
    for mask in 0..256 {
        let values = std::array::from_fn(|i| if mask & (1 << i) == 0 { 1.0 } else { -1.0 });
        let output = marching_cubes(&mut [([0; 3], values)], 2);
        if mask == 0 || mask == 255 {
            assert!(output.is_err());
            continue;
        }
        let mesh = output.expect("mixed signs must produce triangles");
        let mut expected = Vec::<[f32; 3]>::new();
        for [a, b] in EDGES {
            if values[a] != values[b] {
                expected.push(std::array::from_fn(|d| {
                    (CORNERS[a][d] + CORNERS[b][d]) as f32 * 0.5 - 0.5
                }));
            }
        }
        assert_eq!(mesh.vertices.len(), expected.len(), "mask {mask}");
        for point in expected {
            assert!(mesh.vertices.contains(&point), "mask {mask}");
        }
        for [a, b, c] in mesh.faces {
            assert!(a != b && b != c && a != c && (a.max(b).max(c) as usize) < mesh.vertices.len());
        }
    }
}

#[test]
fn adjacent_cells_share_crossings() {
    let values = CORNERS.map(|p| if p[2] == 0 { -1. } else { 1. });
    let m = marching_cubes(&mut [([1, 0, 0], values), ([0, 0, 0], values)], 3).expect("plane");
    assert_eq!((m.vertices.len(), m.faces.len()), (6, 4));
}

#[test]
fn patch_sign_and_distance_follow_the_closest_face_edge_and_vertex() {
    use image_processors::transforms::geometry_texture::{
        sparse::{occupied_patches, signed_patch_distances},
        TriangleSurface,
    };
    let mesh = TriangleSurface {
        vertices: vec![[0., 0., 0.5], [3., 0., 0.5], [0., 3., 0.5]],
        faces: vec![[0, 1, 2]],
    };
    let occupied = occupied_patches(&mesh, 4, 2).expect("triangle crosses the first patch");
    assert!(occupied.contains(&[0, 0, 0]));
    let distances = signed_patch_distances(&mesh, &[[0, 0, 0]], 2).expect("sample a plane");
    assert_eq!(distances, vec![-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5]);
    assert!(signed_patch_distances(&mesh, &[[0, 0, 0]], 0).is_err());
    assert!(occupied_patches(&mesh, 3, 2).is_err());
}

#[test]
fn signed_grid_reverses_winding_and_checks_sign_rows() {
    use image_processors::transforms::geometry_texture::{
        signed_dual_grid_to_mesh, FlexibleDualGrid,
    };
    let grid = FlexibleDualGrid {
        coordinates: vec![[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        vertices: vec![[0.5; 3]; 4],
        intersected: vec![[true, false, false], [false; 3], [false; 3], [false; 3]],
    };
    let first = signed_dual_grid_to_mesh(&grid, &[[false; 3]; 4], 2).expect("outgoing edge");
    let other = signed_dual_grid_to_mesh(&grid, &[[true; 3]; 4], 2).expect("incoming edge");
    assert_eq!(first.faces, vec![[0, 1, 2], [0, 2, 3]]);
    assert_eq!(other.faces, vec![[2, 1, 0], [3, 2, 0]]);
    assert!(signed_dual_grid_to_mesh(&grid, &[], 2).is_err());
}
