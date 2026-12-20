"""Read one closed polygonal surface and find exact finite symmetries of its creases."""

import hashlib
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

TOL = 1e-8  # lengths relative to the bounding-box diagonal


def unit(a):
    return a / np.linalg.norm(a)


def triangulate(face, vertices):
    """Ear clipping preserves concave OBJ polygons and their cyclic winding."""
    points = vertices[face]
    normal = np.cross(points - points[0], np.roll(points, -1, axis=0) - points[0]).sum(axis=0)
    if np.linalg.norm(normal) < 1e-16 or np.max(abs((points - points[0]) @ unit(normal))) > TOL:
        raise ValueError("degenerate or nonplanar OBJ polygon")
    xy = np.delete(points, np.argmax(abs(normal)), axis=1)

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    sense = np.sign(sum(cross(a, b) for a, b in zip(xy, np.roll(xy, -1, axis=0))))
    ids = list(range(len(face)))
    while len(ids) > 3:
        for i, b in enumerate(ids):
            a, c = ids[i - 1], ids[(i + 1) % len(ids)]
            if sense * cross(xy[b] - xy[a], xy[c] - xy[b]) <= 1e-16:
                continue
            if any(
                all(
                    sense * cross(xy[v] - xy[u], xy[j] - xy[u]) >= -1e-16
                    for u, v in ((a, b), (b, c), (c, a))
                )
                for j in ids
                if j not in (a, b, c)
            ):
                continue
            yield [face[a], face[b], face[c]]
            del ids[i]
            break
        else:
            raise ValueError("cannot triangulate OBJ polygon; check winding and self-intersections")
    yield [face[j] for j in ids]


def point_contact_check(v, tri, components):
    """Accept only convex closed shells meeting at one common vertex.

    Maximise every Cartesian coordinate of each pairwise convex intersection:
    all six extrema must equal the shared vertex. This rejects material overlap,
    edge/face contact and disconnected geometries rather than silently taking
    an XOR of overlapping shells in the angular material integrator.
    """
    from scipy.optimize import linprog

    ids = [set(map(int, np.unique(tri[c]))) for c in components]
    common = set.intersection(*ids)
    if len(common) != 1:
        raise ValueError("point-joined shells must share exactly one common vertex")
    contact = v[next(iter(common))]
    inequalities = []
    for indices, component in zip(ids, components):
        a, b, c = v[tri[component]].transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        offsets = np.einsum('ij,ij->i', normals, a)
        if np.max(v[sorted(indices)] @ normals.T-offsets) > TOL:
            raise ValueError("point-joined support requires convex individual shells")
        inequalities.append((normals, offsets))
    for i, (a, b) in enumerate(inequalities):
        for aa, bb in inequalities[i+1:]:
            for direction in np.vstack((np.eye(3), -np.eye(3))):
                result = linprog(direction, A_ub=np.vstack((a, aa)), b_ub=np.r_[b, bb],
                                 bounds=[(None, None)]*3, method='highs')
                if not result.success or np.linalg.norm(result.x-contact) > TOL:
                    raise ValueError("shells intersect beyond their common point")


def read_surface(path, point_joined=False):
    vertices, faces = [], []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        try:
            if fields[0] == "v":
                if len(fields) not in (4, 5):
                    raise ValueError("expected x y z [w]")
                pt = np.array(fields[1:4], float)
                if len(fields) == 5:
                    weight = float(fields[4])
                    if not weight:
                        raise ValueError("zero homogeneous weight")
                    pt /= weight
                vertices.append(pt)
            elif fields[0] == "f":
                raw = [int(s.split("/")[0]) for s in fields[1:]]
                face = [v - 1 if v > 0 else len(vertices) + v for v in raw]
                if len(face) < 3 or 0 in raw or min(face) < 0 or max(face) >= len(vertices):
                    raise ValueError("invalid face indices")
                faces.append(face)
        except (ValueError, IndexError) as err:
            raise ValueError(f"{path}:{line_no}: {err}") from err
    if not faces:
        raise ValueError("OBJ contains no polygonal faces")
    points = np.array(vertices)
    if not np.isfinite(points).all():
        raise ValueError("nonfinite OBJ vertex")
    # Ignore unused vertices; weld identical positions across OBJ material/UV seams.
    used = np.unique(np.concatenate(faces))
    vertices, inverse = np.unique(points[used], axis=0, return_inverse=True)
    lookup = dict(zip(used, inverse))
    origin = vertices.min(axis=0)
    scale = np.linalg.norm(np.ptp(vertices, axis=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("empty extent")
    v = (vertices - origin) / scale
    tri = np.array([t for f in faces for t in triangulate([lookup[k] for k in f], v)], dtype=int)
    edges = defaultdict(list)
    for i, face in enumerate(tri):
        for a, b in zip(face, np.roll(face, -1)):
            edges[tuple(sorted((a, b)))].append((i, int(a < b)))
    adj = [[] for _ in tri]
    for pair in edges.values():
        if len(pair) != 2:
            raise ValueError("OBJ requires a closed two-manifold surface (each edge has two faces)")
        (i, a), (j, b) = pair
        adj[i].append((j, a == b))
        adj[j].append((i, a == b))
    flip, components = {}, []
    for seed in range(len(tri)):
        if seed in flip:
            continue
        component = []
        flip[seed] = False
        todo = deque([seed])
        while todo:
            i = todo.popleft()
            component.append(i)
            for j, opposite in adj[i]:
                parity = flip[i] ^ opposite
                if j in flip and flip[j] != parity:
                    raise ValueError("nonorientable surface")
                if j not in flip:
                    flip[j] = parity
                    todo.append(j)
        components.append(component)
    if len(components) != 1 and not point_joined:
        raise ValueError("OBJ must describe one connected boundary")
    turn = [i for i in flip if flip[i]]
    tri[turn] = tri[turn, ::-1]
    if len(components) > 1:
        for component in components:
            a, b, c = v[tri[component]].transpose(1, 0, 2)
            signed_volume = np.einsum('ij,ij->i', a, np.cross(b, c)).sum()
            if abs(signed_volume) < 1e-15:
                raise ValueError('zero-volume shell')
            if signed_volume < 0:
                tri[component] = tri[component, ::-1]
        point_contact_check(v, tri, components)
    a, b, c = v[tri].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1)
    if min(norms) < 1e-16:
        raise ValueError("degenerate triangle")
    normals /= norms[:, None]
    dv = np.einsum("ij,ij->i", a, np.cross(b, c))
    if abs(dv.sum()) < 1e-15:
        raise ValueError("OBJ has zero enclosed volume")
    center = np.sum(dv[:, None] * (a + b + c), axis=0) / (4 * dv.sum())
    equiv = np.cbrt(abs(dv.sum()) / (8 * np.pi))
    # Coplanar triangulation diagonals have no physical significance.
    creases = defaultdict(set)
    for (i, j), ((t, _), (u, _)) in edges.items():
        if np.linalg.norm(normals[t] - normals[u]) > TOL:
            creases[i].add(j)
            creases[j].add(i)
    for i in list(creases):
        if len(creases[i]) != 2:
            continue
        j, k = creases[i]
        if np.linalg.norm(unit(v[j] - v[i]) + unit(v[k] - v[i])) < TOL:
            creases[j].remove(i)
            creases[k].remove(i)
            creases[j].add(k)
            creases[k].add(j)
            del creases[i]
    corners = sorted(creases)
    ids = {i: k for k, i in enumerate(corners)}
    edges = {tuple(sorted((ids[i], ids[j]))) for i in corners for j in creases[i]}
    return (v - center) / equiv, tri, np.array(corners), edges, origin + scale * center, scale * equiv


def symmetry_group(points, edges):
    """Any isometry is fixed by the images of two non-collinear centred vectors and its determinant."""
    radii = np.linalg.norm(points, axis=1)
    tol = TOL * max(radii)
    tree = cKDTree(points)
    i = int(np.argmax(radii))
    a = unit(points[i])
    j = int(np.argmax(np.linalg.norm(np.cross(a, points), axis=1)))

    def frame(v, w):
        z = unit(v)
        y = unit(np.cross(z, w))
        return np.column_stack((z, y, np.cross(z, y)))

    base = frame(points[i], points[j])
    result = []
    for p in np.where(abs(radii - radii[i]) < tol)[0]:
        for q in np.where(abs(radii - radii[j]) < tol)[0]:
            if abs(np.linalg.norm(points[p] - points[q]) - np.linalg.norm(points[i] - points[j])) > tol:
                continue
            if np.linalg.norm(np.cross(points[p], points[q])) < tol * tol:
                continue
            dest = frame(points[p], points[q])
            for det in [1, -1]:
                op = (dest * [1, det, 1]) @ base.T
                dist, idx = tree.query(points @ op.T)
                if max(dist) > tol or len(set(idx)) != len(points):
                    continue
                if all(tuple(sorted((idx[u], idx[v]))) in edges for u, v in edges):
                    result.append(op)
    return result


def axial_channel(corners, edges):
    """Match both regular hexagonal rims and their actual crease connectivity."""
    if len(corners) != 24 or len(edges) != 36:
        return None
    h = max(corners[:, 2])
    rho = np.linalg.norm(corners[:, :2], axis=1)
    inner, outer = float(min(rho)), float(max(rho))
    if inner <= TOL or outer - inner <= TOL or h <= TOL:
        return None
    tip = corners[np.argmax(rho), :2]
    angle = np.arctan2(tip[1], tip[0]) + np.arange(6) * (np.pi / 3)
    directions = np.column_stack((np.cos(angle), np.sin(angle)))
    expected = np.array([[*(d * r), z] for r in (outer, inner) for z in (-h, h) for d in directions])
    distances, ids = cKDTree(corners).query(expected)
    if max(distances) > TOL or len(set(ids)) != 24:
        return None
    # Ring segments and axial edges only. No rotated bore, taper or cap.
    for i in range(24):
        for j in (i - i % 6 + (i + 1) % 6, i + (6 if i % 12 < 6 else -6)):
            if tuple(sorted((ids[i], ids[j]))) not in edges:
                return None
    return tip, 2 * h / (np.sqrt(3) * outer), inner / outer


def axial_cavities(corners, edges):
    """Recognize MBS-fast type 10 from both vertex positions and the crease graph."""
    if len(corners) != 14 or len(edges) != 30:
        return None
    r = np.linalg.norm(corners[:, :2], axis=1)
    tip = corners[np.argmax(r), :2]
    radius, height = max(r), max(corners[:, 2])
    axial = corners[r < TOL]
    if len(axial) != 2 or radius <= TOL:
        return None
    z0 = max(axial[:, 2])
    if not TOL < z0 < height-TOL:
        return None
    angle = np.arctan2(tip[1], tip[0]) + np.arange(6) * (np.pi/3)
    v = radius * np.column_stack((np.cos(angle), np.sin(angle)))
    expected = np.array([[*xy, z] for z in (-height,height) for xy in v] + [[0,0,-z0],[0,0,z0]])
    distances, ids = cKDTree(corners).query(expected)
    if max(distances) > TOL or len(set(ids)) != 14:
        return None
    # Six vertical creases, both rings and twelve inclined creases to the two tips.
    graph = [(i,i+6) for i in range(6)]
    for k in (0,1):
        for i in range(6):
            graph.extend([(6*k+i,6*k+(i+1)%6),(6*k+i,12+k)])
    if any(tuple(sorted((ids[i],ids[j]))) not in edges for i,j in graph):
        return None
    return tip, 2 * height / (np.sqrt(3) * radius), 1 - z0 / height


def inspect_obj(path, symmetry="auto", point_joined=False):
    v, tri, corners, edges, center, radius = read_surface(path, point_joined)
    group = symmetry_group(v[corners], edges)
    mirrors = []
    order = 1
    z = np.array([0.0, 0.0, 1.0])
    for op in group:
        if np.linalg.det(op) < 0:
            if abs(np.trace(op) - 1) < TOL:
                mirrors.append(unit(np.linalg.svd(op - np.eye(3))[2][0]))
        else:
            angle = np.arccos(np.clip((np.trace(op) - 1) / 2, -1, 1))
            if angle < 1e-6:
                continue
            candidate = round(2 * np.pi / angle)
            if candidate > order and abs(angle * candidate - 2 * np.pi) < 1e-6:
                order = candidate
                z = unit(np.linalg.svd(op - np.eye(3))[2][-1])
    if order == 1 and mirrors:
        z = mirrors[0]
    horizontal = any(np.linalg.norm(np.cross(m, z)) < TOL for m in mirrors)
    vertical = next((m for m in mirrors if abs(np.dot(m, z)) < TOL), None)
    anchor = np.eye(3)[np.argmin(abs(z))]
    x = unit(np.cross(vertical, z)) if vertical is not None else unit(anchor - z * np.dot(z, anchor))
    frame = np.column_stack((x, np.cross(z, x), z))
    aligned = v @ frame
    # Prefer the analytic sector solver when the actual crease graph is the regular hexagonal prism.
    aspect = None
    if order == 6 and horizontal and vertical is not None and len(corners) == 12 and len(edges) == 18:
        p = aligned[corners]
        h = max(p[:, 2])
        top = p[p[:, 2] > 0]
        bottom = p[p[:, 2] < 0]
        if len(top) == len(bottom) == 6 and np.max(np.abs(abs(p[:, 2]) - h)) < TOL:
            tip = top[0, :2]
            rad = np.linalg.norm(tip)
            angle = np.arctan2(tip[1], tip[0])
            ideal = np.column_stack(
                (
                    rad * np.cos(angle + np.arange(6) * np.pi / 3),
                    rad * np.sin(angle + np.arange(6) * np.pi / 3),
                )
            )
            if all(max(cKDTree(cap[:, :2]).query(ideal)[0]) < TOL for cap in [top, bottom]):
                # Built-in Fourier coefficients use zero azimuth through a vertex.
                x = unit(frame[:, :2] @ tip)
                frame = np.column_stack((x, np.cross(z, x), z))
                aligned = v @ frame
                aspect = 2 * h / (np.sqrt(3) * rad)
    channel = cavity = None
    if order == 6 and horizontal and vertical is not None:
        channel = axial_channel(aligned[corners], edges)
        cavity = axial_cavities(aligned[corners], edges)
        if channel is not None or cavity is not None:
            tip, aspect, fraction = channel if channel is not None else cavity
            x = unit(frame[:, :2] @ tip)
            frame = np.column_stack((x, np.cross(z, x), z))
            aligned = v @ frame
    meta = dict(
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        center_obj=center.tolist(),
        equivalent_radius_obj=float(radius),
        body_axes_in_obj=frame.T.tolist(),
        isometries=len(group),
        rotation_order=order,
        horizontal_mirror=horizontal,
        vertical_mirror=vertical is not None,
        mirror_planes=len(mirrors),
        inversion=any(np.max(abs(op + np.eye(3))) < TOL for op in group),
        symmetry=symmetry,
        hex_aspect=aspect,
        point_joined=point_joined,
    )
    if channel is not None:
        meta["bore"] = fraction
    if cavity is not None:
        meta["cavity_mu"] = fraction
    return aligned, tri, meta


def core_geometry(v, tri):
    """Distance from volume centroid to the boundary, and material at the centroid."""
    a, b, c = v[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    heights = np.einsum("ij,ij->i", a, normal)
    inside_projection = np.ones(len(tri), bool)
    nearest = np.full(len(tri), np.inf)
    for x, y in [(a, b), (b, c), (c, a)]:
        edge = y - x
        t = np.clip(-np.einsum("ij,ij->i", x, edge) / np.sum(edge**2, axis=1), 0, 1)
        nearest = np.minimum(nearest, np.linalg.norm(x + t[:, None] * edge, axis=1))
        inside_projection &= np.einsum("ij,ij->i", np.cross(edge, -x), normal) >= 0
    nearest[inside_projection] = np.abs(heights[inside_projection])
    r0 = float(min(nearest))
    na, nb, nc = [np.linalg.norm(x, axis=1) for x in (a, b, c)]
    den = (
        na * nb * nc
        + np.sum(a * b, axis=1) * nc
        + np.sum(b * c, axis=1) * na
        + np.sum(c * a, axis=1) * nb
    )
    omega = 2 * np.arctan2(np.sum(a * np.cross(b, c), axis=1), den).sum()
    return r0, float(max(np.linalg.norm(v, axis=1))), int(r0 > 0 and abs(omega) > 2 * np.pi)
