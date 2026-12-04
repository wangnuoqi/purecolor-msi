"""Prune narrow terminal branches using each region's medial-axis geometry."""
import cv2
import numpy as np
from skimage.morphology import skeletonize


def _neighbors(y, x, skeleton):
    h, w = skeleton.shape
    result = []
    for yy in range(max(0, y - 1), min(h, y + 2)):
        for xx in range(max(0, x - 1), min(w, x + 2)):
            if (yy != y or xx != x) and skeleton[yy, xx]:
                result.append((yy, xx))
    return result


def _trace_terminal_branch(endpoint, skeleton, degree, distance, max_radius):
    path = [endpoint]
    previous = None
    current = endpoint
    for _ in range(skeleton.size):
        choices = [point for point in _neighbors(*current, skeleton) if point != previous]
        if not choices:
            return path, False
        if len(choices) > 1:
            if previous is None:
                following = choices[0]
            else:
                dy, dx = current[0] - previous[0], current[1] - previous[1]
                choices.sort(key=lambda point: (point[0] - current[0]) * dy + (point[1] - current[1]) * dx,
                             reverse=True)
                following = choices[0]
        else:
            following = choices[0]
        path.append(following)
        previous, current = current, following
        if degree[current] >= 3:
            return path[:-1], True
        if distance[current] > max_radius:
            return path[:-1], True
    return path, False


def adaptive_region_opening(region, guide_rgb, min_branch_pixels=3,
                            relative_width=0.55, edge_percentile=70):
    region = np.asarray(region, dtype=bool)
    if not region.any():
        return region.copy(), {'pruned_branches': 0, 'edge_protected_branches': 0}
    skeleton = skeletonize(region)
    neighbor_kernel = np.ones((3, 3), np.uint8)
    neighbor_kernel[1, 1] = 0
    degree = cv2.filter2D(skeleton.astype(np.uint8), cv2.CV_16S,
                          neighbor_kernel,
                          borderType=cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
    center = np.argwhere(skeleton)
    typical_radius = float(np.median(distance[skeleton])) if len(center) else 0.0
    width_limit = max(1.0, 2.0 * typical_radius * relative_width)
    max_radius = width_limit / 2.0

    guide = np.asarray(guide_rgb)
    if guide.ndim == 3:
        gray = cv2.cvtColor(guide.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = guide.astype(np.uint8)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    region_edges = edge[region]
    edge_limit = max(24.0, float(np.percentile(region_edges, edge_percentile)) * 0.8)

    endpoints = [tuple(p) for p in np.argwhere(skeleton & (degree == 1))]
    removed = np.zeros_like(region)
    pruned = protected = 0
    visited = set()
    for endpoint in endpoints:
        branch, attached = _trace_terminal_branch(endpoint, skeleton, degree, distance, max_radius)
        if not attached or len(branch) < min_branch_pixels:
            continue
        key = frozenset(branch)
        if key in visited:
            continue
        visited.add(key)
        radii = np.asarray([distance[p] for p in branch])
        branch_width = float(np.percentile(radii, 80) * 2)
        if branch_width > width_limit or len(branch) < min_branch_pixels:
            continue
        branch_edges = np.asarray([edge[p] for p in branch])
        if float(np.mean(branch_edges)) >= edge_limit:
            protected += 1
            continue
        for (y, x), radius in zip(branch, radii):
            cv2.circle(removed.view(np.uint8), (x, y), max(1, int(np.ceil(radius))), 1, -1)
        pruned += 1
    cleaned = region & ~removed
    return cleaned, {'pruned_branches': pruned, 'edge_protected_branches': protected}
