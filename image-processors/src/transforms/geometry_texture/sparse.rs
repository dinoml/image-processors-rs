//! Patch occupancy and signed distances on sparse sample grids.

use super::{
    cross, dot, normalized, processing::SurfaceBvh, sub, vertex_normals, GeometryError,
    NormalSource, TriangleSurface,
};
use std::collections::{BTreeMap, BTreeSet};

type Point = [f32; 3];

/// Standard marching-cubes corner order with Z as the contiguous axis.
pub const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 1],
    [1, 1, 0],
];
/// Endpoint pairs indexed by classic marching-cubes edge ID.
pub const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

// Classic Marching Cubes topology (CASESCLASSIC, scikit-image mc_meta/LookUpTable.h).
// One hexadecimal edge per corner of each triangle, grouped by eight cases.
const CASES:[&str;32]=[
"- 083 019 183981 12a 08312a 92a029 2832a8a98",
"3b2 0b28b0 19023b 1b219b98b 3a1ba3 0a108a8ba 3903b9ba9 98aa8b",
"478 430734 019847 419471731 12a847 34730412a 92a902847 2a9297273794",
"8473b2 b47b24204 90184723b 47b94b9b2921 3a13ba784 1ba14b1047b4 47890b9bab03 47b4b99ba",
"954 954083 054150 854835315 12a954 30812a495 52a542402 2a5325354348",
"95423b 0b208b495 05401523b 21525828b485 a3ba13954 4950818a18ba 54050b5bab03 54858aa8b",
"978579 930953573 078017157 153357 978957a12 a12950530573 802825857a52 2a5253357",
"7957893b2 95797292027b 23b018178157 b21b17715 958857a13a3b 5705097b010aba0 ba0b03a50807570 ba57b5",
"a65 0835a6 9015a6 1831985a6 165261 165126308 965906026 598582526328",
"23ba65 b08b20a65 01923b5a6 5a61929b298b 63b653513 08b0b50515b6 3b6036065059 65969bb98",
"5a6478 43047365a 1905a6847 a65197173794 612651478 125526304347 847905065026 739794329596269",
"3b2784a65 5a647242027b 01947823b5a6 9219b294b7b45a6 8473b53515b6 51b5b610b7b404b 059065036b63847 65969b4797b9",
"a4964a 4a649a083 a01a60640 83181686461a 149124264 308129249264 024426 832824426",
"a49a64b23 08228b49a4a6 3b201606461a 64161a48121b8b1 964936913b63 8b1810b61914641 3b6360064 648b68",
"7a678a89a 0730a709a67a a671a7178180 a67a71173 126168189867 269291679093739 780706602 732672",
"23ba68a89867 20727b09767a9a7 1801781a767a23b b21b17a61671 896867916b63136 091b67 7807063b0b60 7b6",
"76b 308b76 019b76 819831b76 a126b7 12a3086b7 2902a96b7 6b72a3a83a98",
"723627 708760620 276237019 162186198876 a76a17137 a7617a187108 03707a0a96a7 76a7a88a9",
"684b86 36b306046 86b846901 946963931b36 6846b82a1 12a30b06b046 4b846b0292a9 a93a32943b36463",
"823842462 042462 190234246438 194142246 8138618466a1 a10a06604 4634386a3039a93 a946a4",
"49576b 083495b76 50154076b b76834354315 954a1276b 6b712a083495 76b54a42a402 348354325a52b76",
"723762549 954086062687 362376150540 628687218485158 954a16176137 16a176107870954 40a4a503a6a737a 76a7a854a48a",
"6956b9b89 36b063056095 0b805b01556b 6b3635531 12a95b9b8b56 0b306b09656912a b85b56805a52025 6b36352a3a53",
"589528562382 956960062 158180568382628 156216 13616a386569896 a10a06950560 03856a a56",
"b5a75b b5ab75830 5b75ab190 a75ab7981831 b12b71751 08312717572b 9759279022b7 75272b592328982",
"25a235375 820852875a25 9015a35373a2 982921872a25752 135375 087071175 903935537 987597",
"5845a8ab8 5045b05abb30 01984a8aba45 ab4a45b34941314 2512852b8458 04b0b345b2b151b 0250592b5458b85 9452b3",
"25a352345384 5a2524420 3a235a385458019 5a2524192942 845853351 045105 845853905035 945",
"4b749b9ab 0834979b79ab 1ab1b414074b 3143481a474bab4 4b79b492b912 9749b791b2b1083 b74b42240 b74b42834324",
"29a279237749 9a7974a27870207 37a3a274a1a040a 1a2874 491417713 491417081871 403743 487",
"9a8ab8 30939bb9a 01a0a88ab 31ab3a 12b1b99b8 30939b1292b9 02b80b 32b",
"23828aa89 9a2092 23828a0181a8 1a2 138918 091 038 -",
];

/// Extract a unit-cube mesh from complete, threshold-relative sparse cells.
/// # Errors
/// Reports invalid cells, an empty surface or vertex index overflow.
pub fn marching_cubes(
    cells: &mut [([usize; 3], [f32; 8])],
    resolution: usize,
) -> Result<TriangleSurface, GeometryError> {
    cells.sort_unstable_by_key(|c| c.0);
    let mut edges = BTreeMap::new();
    let mut faces = Vec::new();
    for &(base, values) in cells.iter() {
        if resolution < 2
            || base.iter().any(|&x| x >= resolution - 1)
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(GeometryError::Invalid("marching cubes input"));
        }
        let case = values
            .iter()
            .enumerate()
            .fold(0usize, |s, (i, &v)| s | (usize::from(v < 0.) << i));
        let row = CASES[case / 8]
            .split_ascii_whitespace()
            .nth(case % 8)
            .ok_or(GeometryError::Invalid("cube case"))?;
        for triple in row.as_bytes().as_chunks::<3>().0 {
            let mut face = [0; 3];
            for (out, &code) in face.iter_mut().zip(triple) {
                let [a, b] = EDGES[usize::from(if code >= b'a' {
                    code - b'a' + 10
                } else {
                    code - b'0'
                })];
                let point =
                    |i: usize| -> [usize; 3] { std::array::from_fn(|d| base[d] + CORNERS[i][d]) };
                let (a, b) = if point(a) < point(b) { (a, b) } else { (b, a) };
                let key = (point(a), point(b));
                let id = u32::try_from(edges.len())
                    .map_err(|_| GeometryError::Invalid("vertex capacity"))?;
                let entry = edges.entry(key).or_insert_with(|| {
                    let t = values[a] / (values[a] - values[b]);
                    let v: Point = std::array::from_fn(|d| {
                        let start = key.0[d] as f32;
                        (start + (key.1[d] as f32 - start) * t) / (resolution - 1) as f32 - 0.5
                    });
                    (v, id)
                });
                *out = entry.1;
            }
            faces.push(face);
        }
    }
    if faces.is_empty() {
        return Err(GeometryError::Invalid("no threshold crossings"));
    }
    let mut vertices = Vec::with_capacity(edges.len());
    let mut order = vec![0u32; edges.len()];
    for (v, id) in edges.into_values() {
        order[id as usize] =
            u32::try_from(vertices.len()).map_err(|_| GeometryError::Invalid("vertex capacity"))?;
        vertices.push(v);
    }
    for f in &mut faces {
        *f = f.map(|i| order[i as usize]);
    }
    Ok(TriangleSurface { vertices, faces })
}

/// Repair isolated boundary slivers, then clip complete directed loops using
/// oriented corner angles. Only commit a loop if every new edge fits the bound.
/// # Errors
/// Reports malformed meshes or an invalid edge length.
pub fn fill_bounded_holes(mesh: &mut TriangleSurface, limit: f64) -> Result<(), GeometryError> {
    mesh.validate()?;
    if !limit.is_finite() || limit < 0. {
        return Err(GeometryError::Invalid("edge length"));
    }
    let key = |a: u32, b: u32| (a.min(b), a.max(b));
    let group = |faces: &[[u32; 3]]| {
        let mut edges = BTreeMap::new();
        for side in 0..3 {
            for (i, face) in faces.iter().enumerate() {
                let (a, b) = (face[side], face[(side + 1) % 3]);
                edges.entry(key(a, b)).or_insert((i, a, b, 0usize)).3 += 1;
            }
        }
        let mut counts = vec![0usize; faces.len()];
        for &(i, _, _, n) in edges.values() {
            if n == 1 {
                counts[i] += 1;
            }
        }
        (edges, counts)
    };
    let (mut edges, mut counts) = group(&mesh.faces);
    for &(i, _, _, n) in edges.values() {
        if n > 2 {
            counts[i] = 2;
        }
    }
    if counts.contains(&2) {
        let mut keep = counts.iter();
        mesh.faces.retain(|_| keep.next() != Some(&2));
        (edges, counts) = group(&mesh.faces);
    }
    let mut next = BTreeMap::<u32, Vec<u32>>::new();
    for &(i, a, b, n) in edges.values() {
        if n == 1 && counts[i] < 3 {
            next.entry(b).or_default().push(a);
        }
    }
    let v = |id: u32| mesh.vertices[id as usize];
    let fits = |a, b| {
        let d = sub(v(a), v(b));
        f64::from(dot(d, d)) <= limit * limit
    };
    let mut visited = BTreeSet::new();
    let mut uses = BTreeMap::<u32, usize>::new();
    'boundary: for &start in next.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut polygon = vec![start];
        let mut seen = BTreeSet::from([start]);
        let mut current = start;
        loop {
            let Some(neighbors) = next.get(&current) else {
                continue 'boundary;
            };
            let slot = if neighbors.len() == 1 || current == start {
                0
            } else {
                *uses.entry(current).or_default() % 2
            };
            current = neighbors[slot];
            if current == start {
                break;
            }
            if !seen.insert(current) {
                *uses.entry(current).or_default() += 1;
                continue 'boundary;
            }
            polygon.push(current);
        }
        if polygon.len() < 3 {
            continue;
        }
        let mut normal = [0.; 3];
        for (i, &a) in polygon.iter().enumerate() {
            visited.insert(a);
            *uses.entry(a).or_default() += 1;
            let b = polygon[(i + 1) % polygon.len()];
            if !fits(a, b) {
                continue 'boundary;
            }
            let contribution = cross(v(a), v(b));
            for d in 0..3 {
                normal[d] += contribution[d];
            }
        }
        let mut triangles = Vec::new();
        while polygon.len() > 2 {
            let n = polygon.len();
            let mut best = None;
            let mut minimum = f32::INFINITY;
            for i in 0..n {
                let [a, b, c] = [polygon[(i + n - 1) % n], polygon[i], polygon[(i + 1) % n]];
                if !fits(a, c) {
                    continue;
                }
                let x = sub(v(b), v(a));
                let y = sub(v(c), v(b));
                let mut angle = (-dot(x, y)
                    / ((super::length(x) + 1e-8) * (super::length(y) + 1e-8)))
                    .clamp(-1., 1.)
                    .acos();
                if dot(cross(x, y), normal) < 0. {
                    angle = std::f32::consts::TAU - angle;
                }
                if edges.contains_key(&key(a, c)) {
                    angle += 10.;
                }
                if angle < minimum {
                    minimum = angle;
                    best = Some((i, [a, b, c]));
                }
            }
            let Some((i, triangle)) = best else {
                continue 'boundary;
            };
            triangles.push(triangle);
            polygon.remove(i);
        }
        mesh.faces.extend(triangles);
    }
    Ok(())
}

/// Find occupied patches, including the positive neighbor of each touched voxel.
/// Coordinates are in sample units. The union of voxels claiming a patch is
/// its box extended one voxel towards the negative end of every axis.
/// # Errors
/// Reports an invalid surface or non-divisible grid.
pub fn occupied_patches(
    mesh: &TriangleSurface,
    resolution: usize,
    patch: usize,
) -> Result<Vec<[usize; 3]>, GeometryError> {
    mesh.validate()?;
    if patch == 0 || resolution == 0 || !resolution.is_multiple_of(patch) {
        return Err(GeometryError::Invalid("patch dimensions"));
    }
    let last = resolution / patch - 1;
    let width = patch as f32;
    let mut cells = BTreeSet::new();
    let axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for face in &mesh.faces {
        let [a, b, c] = face.map(|v| mesh.vertices[v as usize]);
        let edges = [sub(b, a), sub(c, b), sub(a, c)];
        let mut planes = Vec::with_capacity(10);
        for n in std::iter::once(cross(edges[0], edges[1])).chain(
            edges
                .into_iter()
                .flat_map(|e| axes.map(|axis| cross(e, axis))),
        ) {
            let [u, v, w] = [a, b, c].map(|p| dot(p, n));
            let radius = (width + 1.) * 0.5 * (n[0].abs() + n[1].abs() + n[2].abs());
            planes.push((n, u.min(v).min(w) - radius, u.max(v).max(w) + radius));
        }
        let [xs, ys, zs] = [0, 1, 2].map(|d| {
            let lo = a[d].min(b[d]).min(c[d]);
            let hi = a[d].max(b[d]).max(c[d]);
            ((lo / width).ceil() as usize).saturating_sub(1)
                ..=(((hi + 1.) / width) as usize).min(last)
        });
        for x in xs {
            for y in ys.clone() {
                for z in zs.clone() {
                    let p = [x, y, z];
                    let center = p.map(|v| v as f32 * width + (width - 1.) * 0.5);
                    if planes
                        .iter()
                        .all(|&(n, lo, hi)| (lo..=hi).contains(&dot(center, n)))
                    {
                        cells.insert(p);
                    }
                }
            }
        }
    }
    Ok(cells.into_iter().collect())
}

/// Evaluate signed distances in Z-fast patch order. Position welding lets coincident
/// triangle corners share angle-weighted normals across disconnected indices.
/// # Errors
/// Reports invalid mesh buffers or patch capacity overflow.
pub fn signed_patch_distances(
    mesh: &TriangleSurface,
    patches: &[[usize; 3]],
    width: usize,
) -> Result<Vec<f32>, GeometryError> {
    mesh.validate()?;
    let voxels = width
        .checked_pow(3)
        .filter(|&v| v > 0)
        .ok_or(GeometryError::Invalid("patch width"))?;
    let count = voxels
        .checked_mul(patches.len())
        .ok_or(GeometryError::Invalid("patch capacity"))?;
    let mut unique = BTreeMap::new();
    let mut welded = TriangleSurface {
        vertices: Vec::new(),
        faces: Vec::with_capacity(mesh.faces.len()),
    };
    for face in &mesh.faces {
        let mut indices = [0; 3];
        for (out, &id) in indices.iter_mut().zip(face) {
            let v = mesh.vertices[id as usize];
            let key = v.map(|s| if s == 0. { 0 } else { s.to_bits() });
            let next = u32::try_from(welded.vertices.len())
                .map_err(|_| GeometryError::Invalid("vertex capacity"))?;
            *out = *unique.entry(key).or_insert_with(|| {
                welded.vertices.push(v);
                next
            });
        }
        welded.faces.push(indices);
    }
    let vertex = vertex_normals(&welded, NormalSource::CornerAngleWeighted)?;
    let mut edge = BTreeMap::new();
    let mut normals = Vec::new();
    let key = |a: u32, b: u32| (a.min(b), a.max(b));
    for face in &welded.faces {
        let [a, b, c] = face.map(|i| welded.vertices[i as usize]);
        let normal = normalized(cross(sub(b, a), sub(c, a)));
        normals.push(normal);
        for i in 0..3 {
            let sum = edge
                .entry(key(face[i], face[(i + 1) % 3]))
                .or_insert([0.; 3]);
            for d in 0..3 {
                sum[d] += normal[d];
            }
        }
    }
    let tree = SurfaceBvh::new(&welded)?;
    let sample = |index: usize| {
        let p = patches[index / voxels];
        let i = index % voxels;
        let local = [i / width / width, i / width % width, i % width];
        let q: Point = std::array::from_fn(|d| p[d] as f32 * width as f32 + local[d] as f32);
        let (closest, distance, f) = tree.closest_face(q);
        let face = welded.faces[f];
        let [a, b, c] = face.map(|v| welded.vertices[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let area = dot(n, n).max(f32::MIN_POSITIVE);
        let u = dot(n, cross(sub(b, closest), sub(c, closest))) / area;
        let v = dot(n, cross(sub(c, closest), sub(a, closest))) / area;
        let bary = [u, v, 1. - u - v];
        let mut axes = [0, 1, 2];
        axes.sort_unstable_by(|&i, &j| bary[i].total_cmp(&bary[j]));
        let [lo, mid, hi] = axes;
        let pseudo = if bary[mid] < 1e-4 {
            vertex[face[hi] as usize]
        } else if bary[lo] < 1e-4 {
            edge[&key(face[mid], face[hi])]
        } else {
            normals[f]
        };
        if dot(sub(q, closest), pseudo) < 0. {
            -distance
        } else {
            distance
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        Ok((0..count).into_par_iter().map(sample).collect())
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..count).map(sample).collect())
}
