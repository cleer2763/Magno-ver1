"""
skeleton_vectorize.py - 스켈레톤 직선화 및 좌표 추출 파이프라인 (GB1 개선 버전)

DH1 파이프라인을 기반으로 LSD 하이브리드, T-교차점 연장, 끝점 스냅 등을 추가한 버전.

파이프라인:
  Stage 0: 그래프 추출 (픽셀 분류 → 교차점 클러스터링 → 에지 추적)
  Stage 1: DP + LSD 하이브리드 단순화 (그래프 기반 DP + LSD 직접 라인 검출 합성)
  Stage 2: 라인 정규화 (H/V 스냅 → 교차점 대각선 제거 → 공선 병합 → 미세 제거
                         → T-교차점 연장 → 끝점 스냅)
  Stage 3: 내보내기 (line_segments.json + 시각화 PNG 4장)

DH1 대비 개선 사항:
  - Stage 0: 조정 가능한 교차점 클러스터 반경
  - Stage 1: LSD 하이브리드 모드 (긴 직선벽 정확도 향상)
  - Stage 2-5 (신규): T-교차점 연장 (벽 교차점 갭 해결)
  - Stage 2-6 (신규): 끝점 스냅 (미세 어긋남 통합)

사용법:
  python line_vectorize/skeleton_vectorize.py
  python line_vectorize/skeleton_vectorize.py --tag "gb1_test" --source-run latest

입력:
  contour_preprocess/runs/<source-run>/*/step6_junction_refine.png
  (폴백: step5_topo_prune.png → step5_centerline.png)

결과:
  line_vectorize/runs/run_001_E2.0_S3.0_M5/
    ├── config.json
    └── <이미지명>/
        ├── step0_graph.png
        ├── step1_simplified.png
        ├── step2_regularized.png
        ├── step3_overlay.png
        └── line_segments.json
"""

import cv2
import numpy as np
import logging
import sys
import json
import argparse
import time
import platform
import math
from pathlib import Path
from collections import deque

# =============================================================================
# ★★★ 사용자 설정 영역 (USER CONFIGURATION) ★★★
# 매개변수를 변경한 후 재실행하면 새로운 run 폴더가 자동 생성됩니다.
# =============================================================================

# Stage 0: 교차점 클러스터링
# 교차점 dilation 반경 (DH1은 고정 3x3, GB1은 조정 가능)
JUNCTION_CLUSTER_RADIUS = 2  # ← 수정 가능

# Stage 1: Douglas-Peucker 단순화
# 원래 픽셀 체인에서 최대 이만큼의 편차(px)를 허용합니다.
DP_EPSILON = 2.0  # ← 수정 가능

# Stage 1: LSD 하이브리드
# LSD로 직접 라인 검출 후 DP 결과와 합성합니다.
USE_LSD_HYBRID = True  # ← 수정 가능 (False면 DH1과 동일하게 DP만 사용)
LSD_MIN_LENGTH = 30.0  # ← 수정 가능 (LSD에서 채택할 최소 선분 길이)

# Stage 2: H/V 스냅 각도 임계값
HV_SNAP_ANGLE_DEG = 3.0  # ← 수정 가능

# Stage 2: 공선 병합 — 수직 거리 허용치
COLLINEAR_DIST_TOL = 2.0  # ← 수정 가능

# Stage 2: 공선 병합 — 갭 허용치
COLLINEAR_GAP_TOL = 15.0  # ← 수정 가능

# Stage 2: 최소 선분 길이
MIN_SEGMENT_LENGTH = 5.0  # ← 수정 가능

# Stage 2: 교차점 대각선 제거 임계값
JUNCTION_DIAG_MAX_LENGTH = 15.0  # ← 수정 가능

# Stage 2-5: T-교차점 연장 (신규)
# H/V 선분의 끝점이 수직 방향 선분에 이 거리(px) 이내이면 연장합니다.
T_JUNCTION_GAP_TOL = 10.0  # ← 수정 가능

# Stage 2-6: 끝점 스냅 (신규)
# 가까운 끝점끼리 이 거리(px) 이내이면 하나의 좌표로 통합합니다.
ENDPOINT_SNAP_DIST = 5.0  # ← 수정 가능

# 입력 소스 run 선택
SOURCE_RUN = "latest"  # ← 수정 가능

# =============================================================================
# ★★★ 사용자 설정 영역 끝 ★★★
# =============================================================================


# -----------------------------------------------------------------------------
# 시스템 설정 (일반적으로 수정 불필요)
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
CONTOUR_RUNS_DIR = PROJECT_DIR / "contour_preprocess" / "runs"
RUNS_DIR = SCRIPT_DIR / "runs"

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("SkeletonVectorize_GB1")

# 8방향 이웃 오프셋 (row, col)
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)]


# =============================================================================
# Stage 0: 그래프 추출
# =============================================================================

def classify_pixels(skeleton):
    """스켈레톤 픽셀을 끝점/체인/교차점으로 분류한다."""
    binary = (skeleton > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D(binary, -1, kernel)
    neighbor_count = neighbor_count * binary

    endpoints = np.argwhere((binary > 0) & (neighbor_count == 1))
    junctions = np.argwhere((binary > 0) & (neighbor_count >= 3))

    return neighbor_count, endpoints, junctions


def cluster_junctions(junctions, img_shape, skeleton, cluster_radius):
    """인접 교차점 픽셀을 하나의 노드로 클러스터링한다.

    GB1 개선: 조정 가능한 dilation 반경.
    """
    if len(junctions) == 0:
        return []

    junc_mask = np.zeros(img_shape, dtype=np.uint8)
    for r, c in junctions:
        junc_mask[r, c] = 255

    skeleton_binary = (skeleton > 0).astype(np.uint8) * 255
    dilate_size = 2 * cluster_radius + 1
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_size, dilate_size))
    junc_dilated = cv2.dilate(junc_mask, dilate_kernel, iterations=1)
    junc_mask = cv2.bitwise_and(junc_dilated, skeleton_binary)

    num_labels, labels = cv2.connectedComponents(junc_mask, connectivity=8)

    clusters = []
    for label_id in range(1, num_labels):
        pixels = np.argwhere(labels == label_id)
        center_r = int(round(pixels[:, 0].mean()))
        center_c = int(round(pixels[:, 1].mean()))
        clusters.append({
            'id': label_id,
            'center': (center_r, center_c),
            'pixels': [tuple(p) for p in pixels]
        })

    return clusters


def build_node_map(endpoints, junction_clusters, img_shape):
    """노드 맵을 구축한다."""
    node_map = np.full(img_shape, -1, dtype=np.int32)
    nodes = []
    node_id = 0

    for cluster in junction_clusters:
        node = {
            'id': node_id,
            'type': 'junction',
            'center': cluster['center'],
            'pixels': cluster['pixels']
        }
        nodes.append(node)
        for r, c in cluster['pixels']:
            node_map[r, c] = node_id
        node_id += 1

    for r, c in endpoints:
        if node_map[r, c] == -1:
            node = {
                'id': node_id,
                'type': 'endpoint',
                'center': (int(r), int(c)),
                'pixels': [(int(r), int(c))]
            }
            nodes.append(node)
            node_map[r, c] = node_id
            node_id += 1

    return node_map, nodes


def trace_edges(skeleton, node_map, nodes):
    """노드 사이의 에지를 추적한다."""
    binary = (skeleton > 0).astype(np.uint8)
    h, w = skeleton.shape
    visited = np.zeros_like(binary, dtype=np.uint8)
    edges = []

    for node in nodes:
        for pr, pc in node['pixels']:
            for dr, dc in NEIGHBOR_OFFSETS:
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < h and 0 <= nc < w and binary[nr, nc] > 0:
                    if node_map[nr, nc] == -1 and visited[nr, nc]:
                        continue
                    if node_map[nr, nc] >= 0 and node_map[nr, nc] != node['id']:
                        other_node_id = node_map[nr, nc]
                        if node['id'] < other_node_id:
                            dup = False
                            for e in edges:
                                if (e['start_node'] == node['id'] and
                                        e['end_node'] == other_node_id and
                                        len(e['pixels']) == 2):
                                    dup = True
                                    break
                            if not dup:
                                edges.append({
                                    'start_node': node['id'],
                                    'end_node': other_node_id,
                                    'pixels': [(pr, pc), (nr, nc)]
                                })
                        continue

                    if node_map[nr, nc] == -1 and not visited[nr, nc]:
                        chain = [(pr, pc)]
                        cr, cc = nr, nc
                        visited[cr, cc] = 1
                        chain.append((cr, cc))

                        found_end = False
                        while True:
                            next_found = False
                            for dr2, dc2 in NEIGHBOR_OFFSETS:
                                nr2, nc2 = cr + dr2, cc + dc2
                                if 0 <= nr2 < h and 0 <= nc2 < w and binary[nr2, nc2] > 0:
                                    if node_map[nr2, nc2] >= 0:
                                        if node_map[nr2, nc2] == node['id']:
                                            continue
                                        chain.append((nr2, nc2))
                                        edges.append({
                                            'start_node': node['id'],
                                            'end_node': node_map[nr2, nc2],
                                            'pixels': chain
                                        })
                                        found_end = True
                                        break
                                    elif not visited[nr2, nc2]:
                                        visited[nr2, nc2] = 1
                                        chain.append((nr2, nc2))
                                        cr, cc = nr2, nc2
                                        next_found = True
                                        break
                            if found_end or not next_found:
                                break

    # 중복 에지 제거
    unique_edges = []
    seen = set()
    for e in edges:
        key = (min(e['start_node'], e['end_node']),
               max(e['start_node'], e['end_node']),
               len(e['pixels']))
        if key not in seen:
            seen.add(key)
            unique_edges.append(e)

    return unique_edges


def find_isolated_loops(skeleton, node_map, visited_from_trace):
    """노드에 연결되지 않은 고립 루프를 탐지한다."""
    binary = (skeleton > 0).astype(np.uint8)
    unvisited = binary.copy()
    unvisited[node_map >= 0] = 0
    unvisited[visited_from_trace > 0] = 0

    if np.count_nonzero(unvisited) == 0:
        return []

    num_labels, labels = cv2.connectedComponents(unvisited, connectivity=8)
    loops = []

    for label_id in range(1, num_labels):
        pixels = np.argwhere(labels == label_id)
        if len(pixels) < 3:
            continue
        ordered = _order_loop_pixels(pixels, unvisited)
        loops.append({
            'start_node': -1,
            'end_node': -1,
            'pixels': ordered
        })

    return loops


def _order_loop_pixels(pixels, mask):
    """루프 픽셀을 연결 순서로 정렬한다."""
    pixel_set = set(tuple(p) for p in pixels)
    start = tuple(pixels[0])
    ordered = [start]
    current = start
    visited = {start}

    while True:
        found = False
        cr, cc = current
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc = cr + dr, cc + dc
            if (nr, nc) in pixel_set and (nr, nc) not in visited:
                ordered.append((nr, nc))
                visited.add((nr, nc))
                current = (nr, nc)
                found = True
                break
        if not found:
            break

    return ordered


def stage0_extract_graph(skeleton, cluster_radius):
    """Stage 0: 스켈레톤에서 그래프를 추출한다."""
    logger.info("    [0-1] 픽셀 분류 (끝점/체인/교차점)")
    neighbor_count, endpoints, junctions = classify_pixels(skeleton)

    logger.info(f"    [0-2] 교차점 클러스터링 (교차점 픽셀: {len(junctions)}개, "
                f"반경: {cluster_radius})")
    junction_clusters = cluster_junctions(junctions, skeleton.shape, skeleton, cluster_radius)

    logger.info(f"    [0-3] 노드 맵 구축 (클러스터: {len(junction_clusters)}, "
                f"끝점: {len(endpoints)})")
    node_map, nodes = build_node_map(endpoints, junction_clusters, skeleton.shape)

    logger.info(f"    [0-4] 에지 추적 (노드: {len(nodes)}개)")
    edges = trace_edges(skeleton, node_map, nodes)

    # 방문 맵 재구성
    visited = np.zeros(skeleton.shape, dtype=np.uint8)
    for e in edges:
        for r, c in e['pixels']:
            if node_map[r, c] == -1:
                visited[r, c] = 1

    logger.info(f"    [0-5] 고립 루프 탐지")
    loops = find_isolated_loops(skeleton, node_map, visited)
    if loops:
        logger.info(f"         발견된 루프: {len(loops)}개")
        edges.extend(loops)

    num_junctions = sum(1 for n in nodes if n['type'] == 'junction')
    num_endpoints = sum(1 for n in nodes if n['type'] == 'endpoint')

    stats = {
        'num_nodes': len(nodes),
        'num_junctions': num_junctions,
        'num_endpoints': num_endpoints,
        'num_edges': len(edges),
        'num_loops': len(loops),
    }
    logger.info(f"    그래프: 노드 {len(nodes)}개 (교차점 {num_junctions}, "
                f"끝점 {num_endpoints}), 에지 {len(edges)}개")

    return nodes, edges, stats


# =============================================================================
# Stage 1: DP + LSD 하이브리드 단순화
# =============================================================================

def _dp_simplify(edges, epsilon):
    """Douglas-Peucker로 에지의 픽셀 체인을 단순화한다."""
    segments = []
    for edge in edges:
        pixels = edge['pixels']
        if len(pixels) < 2:
            continue

        pts = np.array([(c, r) for r, c in pixels], dtype=np.float32)
        pts = pts.reshape(-1, 1, 2)

        approx = cv2.approxPolyDP(pts, epsilon, closed=False)
        approx = approx.reshape(-1, 2)

        for i in range(len(approx) - 1):
            x1, y1 = int(round(approx[i][0])), int(round(approx[i][1]))
            x2, y2 = int(round(approx[i + 1][0])), int(round(approx[i + 1][1]))
            segments.append((x1, y1, x2, y2))

    return segments


def _lsd_detect(skeleton, min_length):
    """LSD (Line Segment Detector)로 직접 라인을 검출한다.

    스켈레톤 이미지에서 직접 선분을 검출하여
    긴 직선 벽에 대해 더 정확한 결과를 얻는다.
    """
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, widths, precs, nfas = lsd.detect(skeleton)
    except Exception:
        logger.warning("    LSD 검출 실패 — DP 결과만 사용")
        return []

    if lines is None:
        return []

    segments = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if length >= min_length:
            segments.append((int(round(x1)), int(round(y1)),
                             int(round(x2)), int(round(y2))))

    return segments


def _merge_dp_lsd(dp_segments, lsd_segments, overlap_tol=5.0):
    """DP 결과와 LSD 결과를 합성한다.

    전략:
    - LSD에서 검출된 긴 선분이 DP의 여러 짧은 선분을 대체할 수 있는지 확인
    - LSD 선분이 DP 선분과 충분히 겹치면 LSD 선분을 우선 사용
    - LSD에서 커버되지 않는 DP 선분은 그대로 유지
    """
    if not lsd_segments:
        return dp_segments

    # 각 DP 선분이 LSD 선분에 의해 "커버"되는지 확인
    dp_covered = [False] * len(dp_segments)

    for lsd_seg in lsd_segments:
        lx1, ly1, lx2, ly2 = lsd_seg
        lsd_len = math.sqrt((lx2 - lx1) ** 2 + (ly2 - ly1) ** 2)

        for i, dp_seg in enumerate(dp_segments):
            if dp_covered[i]:
                continue
            dx1, dy1, dx2, dy2 = dp_seg

            # DP 선분의 중점이 LSD 선분에 가까운지 확인
            mid_x = (dx1 + dx2) / 2.0
            mid_y = (dy1 + dy2) / 2.0
            dist = _point_to_segment_dist(mid_x, mid_y, lx1, ly1, lx2, ly2)

            if dist <= overlap_tol:
                dp_covered[i] = True

    # 결과 합성: LSD 선분 + 커버되지 않은 DP 선분
    result = list(lsd_segments)
    for i, dp_seg in enumerate(dp_segments):
        if not dp_covered[i]:
            result.append(dp_seg)

    return result


def _point_to_segment_dist(px, py, x1, y1, x2, y2):
    """점 (px, py)에서 선분 (x1,y1)-(x2,y2)까지의 최소 거리."""
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)

    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / length_sq))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    return math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)


def stage1_simplify(edges, skeleton, epsilon, use_lsd, lsd_min_length):
    """Stage 1: DP + LSD 하이브리드 단순화."""
    # Douglas-Peucker
    dp_segments = _dp_simplify(edges, epsilon)
    logger.info(f"    DP 단순화: 에지 {len(edges)}개 → 선분 {len(dp_segments)}개 "
                f"(epsilon={epsilon})")

    if not use_lsd:
        return dp_segments

    # LSD 검출
    lsd_segments = _lsd_detect(skeleton, lsd_min_length)
    logger.info(f"    LSD 검출: {len(lsd_segments)}개 선분 "
                f"(min_length={lsd_min_length})")

    if not lsd_segments:
        return dp_segments

    # 합성
    merged = _merge_dp_lsd(dp_segments, lsd_segments)
    logger.info(f"    하이브리드 합성: DP {len(dp_segments)} + LSD {len(lsd_segments)} "
                f"→ {len(merged)}개")

    return merged


# =============================================================================
# Stage 2: 라인 정규화
# =============================================================================

def _segment_angle_deg(seg):
    """선분의 각도를 0~180도 범위로 계산한다."""
    x1, y1, x2, y2 = seg
    dx = x2 - x1
    dy = y2 - y1
    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 180.0
    return angle


def _segment_length(seg):
    """선분의 길이를 계산한다."""
    x1, y1, x2, y2 = seg
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def _classify_orientation(seg, snap_angle):
    """선분의 방향을 H/V/D로 분류한다."""
    angle = _segment_angle_deg(seg)
    if angle <= snap_angle or angle >= (180.0 - snap_angle):
        return 'H'
    if abs(angle - 90.0) <= snap_angle:
        return 'V'
    return 'D'


def hv_snap(segments, snap_angle_deg):
    """수평/수직에 가까운 선분을 정확한 H/V로 보정한다."""
    snapped = []
    for seg in segments:
        x1, y1, x2, y2 = seg
        orient = _classify_orientation(seg, snap_angle_deg)

        if orient == 'H':
            y_avg = int(round((y1 + y2) / 2.0))
            snapped.append((x1, y_avg, x2, y_avg))
        elif orient == 'V':
            x_avg = int(round((x1 + x2) / 2.0))
            snapped.append((x_avg, y1, x_avg, y2))
        else:
            snapped.append(seg)

    h_count = sum(1 for s in snapped if _classify_orientation(s, snap_angle_deg) == 'H')
    v_count = sum(1 for s in snapped if _classify_orientation(s, snap_angle_deg) == 'V')
    d_count = len(snapped) - h_count - v_count
    logger.info(f"    H/V 스냅: H={h_count}, V={v_count}, D={d_count}")

    return snapped


def merge_collinear(segments, snap_angle_deg, dist_tol, gap_tol):
    """같은 방향, 같은 라인에 있는 선분을 하나로 병합한다."""
    h_segs = []
    v_segs = []
    d_segs = []

    for seg in segments:
        orient = _classify_orientation(seg, snap_angle_deg)
        if orient == 'H':
            h_segs.append(seg)
        elif orient == 'V':
            v_segs.append(seg)
        else:
            d_segs.append(seg)

    merged = []
    merged.extend(_merge_hv_group(h_segs, axis='H', dist_tol=dist_tol, gap_tol=gap_tol))
    merged.extend(_merge_hv_group(v_segs, axis='V', dist_tol=dist_tol, gap_tol=gap_tol))
    merged.extend(_merge_diagonal_group(d_segs, dist_tol=dist_tol, gap_tol=gap_tol))

    logger.info(f"    공선 병합: {len(segments)}개 → {len(merged)}개")
    return merged


def _merge_hv_group(segs, axis, dist_tol, gap_tol):
    """수평 또는 수직 선분 그룹을 병합한다."""
    if not segs:
        return []

    if axis == 'H':
        key_fn = lambda s: (s[1] + s[3]) / 2.0
        range_fn = lambda s: (min(s[0], s[2]), max(s[0], s[2]))
    else:
        key_fn = lambda s: (s[0] + s[2]) / 2.0
        range_fn = lambda s: (min(s[1], s[3]), max(s[1], s[3]))

    sorted_segs = sorted(segs, key=key_fn)

    groups = []
    current_group = [sorted_segs[0]]
    current_key = key_fn(sorted_segs[0])

    for seg in sorted_segs[1:]:
        k = key_fn(seg)
        if abs(k - current_key) <= dist_tol:
            current_group.append(seg)
        else:
            groups.append(current_group)
            current_group = [seg]
            current_key = k
    groups.append(current_group)

    result = []
    for group in groups:
        result.extend(_merge_overlapping_ranges(group, axis, range_fn, key_fn, gap_tol))

    return result


def _merge_overlapping_ranges(group, axis, range_fn, key_fn, gap_tol):
    """그룹 내 겹치거나 근접한 범위의 선분을 병합한다."""
    if not group:
        return []

    intervals = []
    for seg in group:
        lo, hi = range_fn(seg)
        intervals.append((lo, hi, seg))
    intervals.sort(key=lambda x: x[0])

    merged = []
    cur_lo, cur_hi, cur_seg = intervals[0]
    cur_keys = [key_fn(cur_seg)]

    for lo, hi, seg in intervals[1:]:
        if lo <= cur_hi + gap_tol:
            cur_hi = max(cur_hi, hi)
            cur_keys.append(key_fn(seg))
        else:
            avg_key = int(round(sum(cur_keys) / len(cur_keys)))
            if axis == 'H':
                merged.append((int(round(cur_lo)), avg_key,
                               int(round(cur_hi)), avg_key))
            else:
                merged.append((avg_key, int(round(cur_lo)),
                               avg_key, int(round(cur_hi))))
            cur_lo, cur_hi = lo, hi
            cur_keys = [key_fn(seg)]

    avg_key = int(round(sum(cur_keys) / len(cur_keys)))
    if axis == 'H':
        merged.append((int(round(cur_lo)), avg_key,
                       int(round(cur_hi)), avg_key))
    else:
        merged.append((avg_key, int(round(cur_lo)),
                       avg_key, int(round(cur_hi))))

    return merged


def _merge_diagonal_group(segs, dist_tol, gap_tol):
    """대각선 선분을 병합한다."""
    if not segs:
        return []

    ANGLE_TOL = 5.0
    sorted_segs = sorted(segs, key=_segment_angle_deg)
    groups = []
    current_group = [sorted_segs[0]]
    current_angle = _segment_angle_deg(sorted_segs[0])

    for seg in sorted_segs[1:]:
        angle = _segment_angle_deg(seg)
        if abs(angle - current_angle) <= ANGLE_TOL:
            current_group.append(seg)
        else:
            groups.append(current_group)
            current_group = [seg]
            current_angle = angle
    groups.append(current_group)

    result = []
    for group in groups:
        result.extend(_merge_diagonal_nearby(group, dist_tol, gap_tol))

    return result


def _point_to_line_dist(px, py, x1, y1, x2, y2):
    """점에서 직선까지의 거리."""
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / math.sqrt(length_sq)


def _merge_diagonal_nearby(group, dist_tol, gap_tol):
    """같은 각도 그룹의 대각선 선분 중 근접한 것을 병합한다."""
    if len(group) <= 1:
        return group

    merged = list(group)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            seg_i = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                seg_j = merged[j]
                mx, my = (seg_j[0] + seg_j[2]) / 2, (seg_j[1] + seg_j[3]) / 2
                d = _point_to_line_dist(mx, my, *seg_i)
                if d <= dist_tol:
                    endpoints_i = [(seg_i[0], seg_i[1]), (seg_i[2], seg_i[3])]
                    endpoints_j = [(seg_j[0], seg_j[1]), (seg_j[2], seg_j[3])]
                    min_gap = min(
                        math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
                        for a in endpoints_i for b in endpoints_j
                    )
                    combined_len = _segment_length(seg_i) + _segment_length(seg_j)
                    if min_gap <= combined_len / 2 + gap_tol:
                        all_pts = endpoints_i + endpoints_j
                        max_dist = 0
                        best_pair = (all_pts[0], all_pts[1])
                        for a in all_pts:
                            for b in all_pts:
                                d_ab = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
                                if d_ab > max_dist:
                                    max_dist = d_ab
                                    best_pair = (a, b)
                        seg_i = (best_pair[0][0], best_pair[0][1],
                                 best_pair[1][0], best_pair[1][1])
                        used[j] = True
                        changed = True
            new_merged.append(seg_i)
            used[i] = True
        merged = new_merged

    return merged


def remove_short_segments(segments, min_length):
    """최소 길이 미만의 선분을 제거한다."""
    result = [seg for seg in segments if _segment_length(seg) >= min_length]
    removed = len(segments) - len(result)
    if removed > 0:
        logger.info(f"    미세 선분 제거: {removed}개 제거 (< {min_length}px)")
    return result


def remove_junction_diagonals(segments, snap_angle_deg, max_diag_length):
    """교차점 근처의 짧은 대각선 전환 선분을 제거한다."""
    result = []
    removed = 0
    for seg in segments:
        orient = _classify_orientation(seg, snap_angle_deg)
        length = _segment_length(seg)
        if orient == 'D' and length < max_diag_length:
            removed += 1
        else:
            result.append(seg)
    if removed > 0:
        logger.info(f"    교차점 대각선 제거: {removed}개 제거 (D < {max_diag_length}px)")
    return result


def extend_t_junctions(segments, snap_angle_deg, gap_tol):
    """T-교차점에서 H/V 선분을 수직 방향 선분까지 연장한다.

    GB1 신규: 벽 교차점에서 갭이 발생하는 문제를 해결한다.
    H 선분의 끝점이 V 선분에 가까우면 V 선분까지 연장하고,
    V 선분의 끝점이 H 선분에 가까우면 H 선분까지 연장한다.
    """
    h_segs = []
    v_segs = []
    d_segs = []

    for seg in segments:
        orient = _classify_orientation(seg, snap_angle_deg)
        if orient == 'H':
            h_segs.append(list(seg))
        elif orient == 'V':
            v_segs.append(list(seg))
        else:
            d_segs.append(seg)

    extended = 0

    # H 선분의 끝점을 V 선분까지 연장
    for h_seg in h_segs:
        hx1, hy, hx2, _ = h_seg
        h_left = min(hx1, hx2)
        h_right = max(hx1, hx2)

        for v_seg in v_segs:
            vx, vy1, _, vy2 = v_seg
            v_top = min(vy1, vy2)
            v_bottom = max(vy1, vy2)

            # H의 y좌표가 V의 y 범위 안에 있는지 확인
            if not (v_top - gap_tol <= hy <= v_bottom + gap_tol):
                continue

            # H의 왼쪽 끝점이 V에 가까운 경우
            if 0 < (h_left - vx) <= gap_tol:
                if h_seg[0] == h_left:
                    h_seg[0] = vx
                else:
                    h_seg[2] = vx
                extended += 1

            # H의 오른쪽 끝점이 V에 가까운 경우
            if 0 < (vx - h_right) <= gap_tol:
                if h_seg[0] == h_right:
                    h_seg[0] = vx
                else:
                    h_seg[2] = vx
                extended += 1

    # V 선분의 끝점을 H 선분까지 연장
    for v_seg in v_segs:
        vx, vy1, _, vy2 = v_seg
        v_top = min(vy1, vy2)
        v_bottom = max(vy1, vy2)

        for h_seg in h_segs:
            hx1, hy, hx2, _ = h_seg
            h_left = min(hx1, hx2)
            h_right = max(hx1, hx2)

            # V의 x좌표가 H의 x 범위 안에 있는지 확인
            if not (h_left - gap_tol <= vx <= h_right + gap_tol):
                continue

            # V의 위쪽 끝점이 H에 가까운 경우
            if 0 < (v_top - hy) <= gap_tol:
                if v_seg[1] == v_top:
                    v_seg[1] = hy
                else:
                    v_seg[3] = hy
                extended += 1

            # V의 아래쪽 끝점이 H에 가까운 경우
            if 0 < (hy - v_bottom) <= gap_tol:
                if v_seg[1] == v_bottom:
                    v_seg[1] = hy
                else:
                    v_seg[3] = hy
                extended += 1

    if extended > 0:
        logger.info(f"    T-교차점 연장: {extended}개 끝점 연장")

    result = [tuple(s) for s in h_segs] + [tuple(s) for s in v_segs] + list(d_segs)
    return result


def snap_endpoints(segments, snap_dist):
    """가까운 끝점끼리 하나의 좌표로 통합한다.

    GB1 신규: 여러 선분이 같은 점에서 만나야 하는데
    미세하게 어긋나는 문제를 해결한다.
    """
    # 모든 끝점 수집
    all_endpoints = []
    for seg in segments:
        x1, y1, x2, y2 = seg
        all_endpoints.append((x1, y1))
        all_endpoints.append((x2, y2))

    # 끝점 클러스터링 (간단한 greedy 방식)
    snap_map = {}  # (x, y) → (snap_x, snap_y)
    clusters = []

    for pt in all_endpoints:
        found = False
        for cluster in clusters:
            # 클러스터 중심과의 거리 확인
            cx = sum(p[0] for p in cluster) / len(cluster)
            cy = sum(p[1] for p in cluster) / len(cluster)
            if math.sqrt((pt[0] - cx) ** 2 + (pt[1] - cy) ** 2) <= snap_dist:
                cluster.append(pt)
                found = True
                break
        if not found:
            clusters.append([pt])

    # 스냅 맵 구성
    snapped_count = 0
    for cluster in clusters:
        if len(cluster) > 1:
            cx = int(round(sum(p[0] for p in cluster) / len(cluster)))
            cy = int(round(sum(p[1] for p in cluster) / len(cluster)))
            for pt in cluster:
                snap_map[pt] = (cx, cy)
            snapped_count += len(cluster)

    if snapped_count == 0:
        return segments

    # 선분에 스냅 적용
    result = []
    for seg in segments:
        x1, y1, x2, y2 = seg
        pt1 = (x1, y1)
        pt2 = (x2, y2)
        if pt1 in snap_map:
            x1, y1 = snap_map[pt1]
        if pt2 in snap_map:
            x2, y2 = snap_map[pt2]
        # 스냅 후 길이 0인 선분 제거
        if x1 != x2 or y1 != y2:
            result.append((x1, y1, x2, y2))

    logger.info(f"    끝점 스냅: {snapped_count}개 끝점 → {len(clusters)}개 클러스터로 통합")
    return result


def stage2_regularize(segments, snap_angle_deg, dist_tol, gap_tol, min_length,
                      junction_diag_max_length, t_junction_gap_tol, endpoint_snap_dist):
    """Stage 2: 선분 정규화 (GB1 확장 버전).

    DH1의 4단계 + T-교차점 연장 + 끝점 스냅 = 6단계.
    """
    logger.info("    [2-1] H/V 스냅")
    segments = hv_snap(segments, snap_angle_deg)

    logger.info("    [2-2] 교차점 대각선 제거")
    segments = remove_junction_diagonals(segments, snap_angle_deg,
                                          junction_diag_max_length)

    logger.info("    [2-3] 공선 병합")
    segments = merge_collinear(segments, snap_angle_deg, dist_tol, gap_tol)

    logger.info("    [2-4] 미세 선분 제거")
    segments = remove_short_segments(segments, min_length)

    logger.info("    [2-5] T-교차점 연장")
    segments = extend_t_junctions(segments, snap_angle_deg, t_junction_gap_tol)

    logger.info("    [2-6] 끝점 스냅")
    segments = snap_endpoints(segments, endpoint_snap_dist)

    return segments


# =============================================================================
# Stage 3: 시각화 및 내보내기
# =============================================================================

def _get_edge_colors(n):
    """에지 시각화용 다양한 색상 생성."""
    colors = []
    for i in range(n):
        hue = int(180 * i / max(n, 1))
        color_hsv = np.uint8([[[hue, 255, 200]]])
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(int(c) for c in color_bgr))
    return colors


def viz_step0_graph(skeleton, nodes, edges, output_path):
    """step0_graph.png: 그래프 노드+에지 시각화."""
    canvas = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
    canvas[skeleton > 0] = (60, 60, 60)

    edge_colors = _get_edge_colors(len(edges))
    for idx, edge in enumerate(edges):
        color = edge_colors[idx]
        pixels = edge['pixels']
        for r, c in pixels:
            if 0 <= r < canvas.shape[0] and 0 <= c < canvas.shape[1]:
                canvas[r, c] = color

    for node in nodes:
        r, c = node['center']
        if node['type'] == 'junction':
            cv2.circle(canvas, (c, r), 3, (0, 0, 255), -1)
        else:
            cv2.circle(canvas, (c, r), 3, (0, 255, 0), -1)

    cv2.imwrite(str(output_path), canvas)


def viz_step1_simplified(skeleton, segments, output_path):
    """step1_simplified.png: 단순화 결과 시각화."""
    canvas = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
    canvas[skeleton > 0] = (60, 60, 60)

    seg_colors = _get_edge_colors(len(segments))
    for idx, seg in enumerate(segments):
        x1, y1, x2, y2 = seg
        cv2.line(canvas, (x1, y1), (x2, y2), seg_colors[idx], 1, cv2.LINE_AA)

    for seg in segments:
        x1, y1, x2, y2 = seg
        cv2.circle(canvas, (x1, y1), 2, (255, 255, 255), -1)
        cv2.circle(canvas, (x2, y2), 2, (255, 255, 255), -1)

    cv2.imwrite(str(output_path), canvas)


def viz_step2_regularized(segments, img_shape, snap_angle_deg, output_path):
    """step2_regularized.png: 정규화 최종 시각화."""
    h, w = img_shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    COLOR_H = (0, 255, 255)    # 노랑
    COLOR_V = (255, 200, 50)   # 하늘
    COLOR_D = (200, 200, 0)    # 청록

    for seg in segments:
        orient = _classify_orientation(seg, snap_angle_deg)
        if orient == 'H':
            color = COLOR_H
        elif orient == 'V':
            color = COLOR_V
        else:
            color = COLOR_D
        x1, y1, x2, y2 = seg
        cv2.line(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    cv2.imwrite(str(output_path), canvas)


def viz_step3_overlay(skeleton, segments, snap_angle_deg, output_path):
    """step3_overlay.png: 최종 선분 + 스켈레톤 오버레이."""
    canvas = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

    COLOR_H = (0, 140, 255)    # 주황
    COLOR_V = (255, 100, 0)    # 파랑
    COLOR_D = (200, 200, 0)    # 청록

    for seg in segments:
        orient = _classify_orientation(seg, snap_angle_deg)
        if orient == 'H':
            color = COLOR_H
        elif orient == 'V':
            color = COLOR_V
        else:
            color = COLOR_D
        x1, y1, x2, y2 = seg
        cv2.line(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    cv2.imwrite(str(output_path), canvas)


def export_json(segments, image_name, img_shape, graph_stats, snap_angle_deg, output_path):
    """line_segments.json을 내보낸다."""
    h, w = img_shape
    seg_list = []

    for idx, seg in enumerate(segments):
        x1, y1, x2, y2 = seg
        length = _segment_length(seg)
        angle = _segment_angle_deg(seg)
        orient = _classify_orientation(seg, snap_angle_deg)
        seg_list.append({
            'id': f'seg_{idx + 1:03d}',
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
            'length_px': round(length, 1),
            'angle_deg': round(angle, 1),
            'orientation': orient,
        })

    data = {
        'image_name': image_name,
        'image_size': {'width': w, 'height': h},
        'num_segments': len(seg_list),
        'graph_stats': graph_stats,
        'pipeline_version': 'GB1',
        'line_segments': seg_list,
    }

    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# =============================================================================
# 유틸리티 함수들
# =============================================================================

def get_all_params():
    """현재 설정된 모든 매개변수를 딕셔너리로 반환한다."""
    return {
        "JUNCTION_CLUSTER_RADIUS": JUNCTION_CLUSTER_RADIUS,
        "DP_EPSILON": DP_EPSILON,
        "USE_LSD_HYBRID": USE_LSD_HYBRID,
        "LSD_MIN_LENGTH": LSD_MIN_LENGTH,
        "HV_SNAP_ANGLE_DEG": HV_SNAP_ANGLE_DEG,
        "COLLINEAR_DIST_TOL": COLLINEAR_DIST_TOL,
        "COLLINEAR_GAP_TOL": COLLINEAR_GAP_TOL,
        "MIN_SEGMENT_LENGTH": MIN_SEGMENT_LENGTH,
        "JUNCTION_DIAG_MAX_LENGTH": JUNCTION_DIAG_MAX_LENGTH,
        "T_JUNCTION_GAP_TOL": T_JUNCTION_GAP_TOL,
        "ENDPOINT_SNAP_DIST": ENDPOINT_SNAP_DIST,
        "SOURCE_RUN": SOURCE_RUN,
    }


def build_param_summary(params):
    """매개변수를 폴더 이름용 약어 문자열로 변환한다."""
    lsd_tag = "LSD" if params['USE_LSD_HYBRID'] else "DP"
    return (
        f"E{params['DP_EPSILON']}"
        f"_{lsd_tag}"
        f"_S{params['HV_SNAP_ANGLE_DEG']}"
        f"_M{int(params['MIN_SEGMENT_LENGTH'])}"
    )


def get_next_run_number(runs_dir):
    """runs 디렉토리에서 다음 run 번호를 반환한다."""
    if not runs_dir.exists():
        return 1
    existing = [d.name for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not existing:
        return 1
    numbers = []
    for name in existing:
        parts = name.split("_")
        if len(parts) >= 2:
            try:
                numbers.append(int(parts[1]))
            except ValueError:
                pass
    return max(numbers, default=0) + 1


def create_run_folder(runs_dir, params, tag=None):
    """새 run 폴더를 생성하고 경로를 반환한다."""
    run_num = get_next_run_number(runs_dir)
    run_id = f"run_{run_num:03d}"
    param_summary = build_param_summary(params)

    if tag:
        folder_name = f"{run_id}_{tag}_{param_summary}"
    else:
        folder_name = f"{run_id}_{param_summary}"

    run_dir = runs_dir / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, run_id, folder_name


def resolve_source_run(source_run_setting):
    """소스 run 폴더를 해석한다."""
    if source_run_setting == "latest":
        if not CONTOUR_RUNS_DIR.exists():
            logger.error(f"contour_preprocess/runs 디렉토리가 없습니다: {CONTOUR_RUNS_DIR}")
            sys.exit(1)
        runs = sorted([d for d in CONTOUR_RUNS_DIR.iterdir()
                        if d.is_dir() and d.name.startswith("run_")])
        if not runs:
            logger.error(f"contour_preprocess/runs에 run 폴더가 없습니다")
            sys.exit(1)
        return runs[-1]
    else:
        path = CONTOUR_RUNS_DIR / source_run_setting
        if not path.exists():
            logger.error(f"소스 run 폴더가 없습니다: {path}")
            sys.exit(1)
        return path


def find_skeleton_images(source_run_dir):
    """소스 run 디렉토리에서 최종 스켈레톤 이미지를 찾는다.

    GB1 개선: step6_junction_refine.png → step5_topo_prune.png →
    step5_centerline.png 순서로 폴백한다.
    """
    candidates = ["step6_junction_refine.png", "step5_topo_prune.png",
                   "step5_centerline.png"]
    images = []

    for subdir in sorted(source_run_dir.iterdir()):
        if subdir.is_dir():
            for candidate in candidates:
                skeleton_path = subdir / candidate
                if skeleton_path.exists():
                    images.append((subdir.name, skeleton_path))
                    break

    return images


def save_config(run_dir, run_id, folder_name, tag, params, source_run,
                results, total_time):
    """config.json을 저장한다."""
    config = {
        "run_id": run_id,
        "run_folder": folder_name,
        "tag": tag,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pipeline_version": "GB1",
        "source_run": str(source_run),
        "parameters": params,
        "results": results,
        "total_processing_time_seconds": round(total_time, 2),
        "system_info": {
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
        }
    }
    config_path = run_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"설정 저장: {config_path}")


# =============================================================================
# 이미지 처리
# =============================================================================

def process_single_image(img_name, skeleton_path, output_dir, params):
    """단일 이미지에 대해 전체 파이프라인을 실행한다."""
    t0 = time.time()
    img_out_dir = output_dir / img_name
    img_out_dir.mkdir(parents=True, exist_ok=True)

    # 스켈레톤 로드
    skeleton = cv2.imread(str(skeleton_path), cv2.IMREAD_GRAYSCALE)
    if skeleton is None:
        logger.error(f"스켈레톤 로드 실패: {skeleton_path}")
        return None

    # 이진화 보장
    _, skeleton = cv2.threshold(skeleton, 127, 255, cv2.THRESH_BINARY)
    skeleton_px = int(np.count_nonzero(skeleton))
    logger.info(f"  스켈레톤: {skeleton.shape[1]}x{skeleton.shape[0]}, {skeleton_px}px "
                f"(소스: {skeleton_path.name})")

    # ------------------------------------------------------------------
    # Stage 0: 그래프 추출
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 0] 그래프 추출 (클러스터 반경={params['JUNCTION_CLUSTER_RADIUS']})")
    nodes, edges, graph_stats = stage0_extract_graph(skeleton,
                                                      params['JUNCTION_CLUSTER_RADIUS'])
    viz_step0_graph(skeleton, nodes, edges, img_out_dir / "step0_graph.png")
    logger.info(f"  → step0_graph.png 저장")

    # ------------------------------------------------------------------
    # Stage 1: DP + LSD 하이브리드 단순화
    # ------------------------------------------------------------------
    mode = "DP+LSD 하이브리드" if params['USE_LSD_HYBRID'] else "DP 전용"
    logger.info(f"  [Stage 1] {mode} 단순화 (epsilon={params['DP_EPSILON']})")
    raw_segments = stage1_simplify(edges, skeleton, params['DP_EPSILON'],
                                   params['USE_LSD_HYBRID'],
                                   params['LSD_MIN_LENGTH'])
    viz_step1_simplified(skeleton, raw_segments, img_out_dir / "step1_simplified.png")
    logger.info(f"  → step1_simplified.png 저장")

    # ------------------------------------------------------------------
    # Stage 2: 라인 정규화 (확장)
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 2] 라인 정규화 (확장)")
    final_segments = stage2_regularize(
        raw_segments,
        params['HV_SNAP_ANGLE_DEG'],
        params['COLLINEAR_DIST_TOL'],
        params['COLLINEAR_GAP_TOL'],
        params['MIN_SEGMENT_LENGTH'],
        params['JUNCTION_DIAG_MAX_LENGTH'],
        params['T_JUNCTION_GAP_TOL'],
        params['ENDPOINT_SNAP_DIST'],
    )
    viz_step2_regularized(
        final_segments, skeleton.shape,
        params['HV_SNAP_ANGLE_DEG'],
        img_out_dir / "step2_regularized.png"
    )
    logger.info(f"  → step2_regularized.png 저장")

    # ------------------------------------------------------------------
    # Stage 3: 내보내기
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 3] 내보내기")
    viz_step3_overlay(
        skeleton, final_segments,
        params['HV_SNAP_ANGLE_DEG'],
        img_out_dir / "step3_overlay.png"
    )
    export_json(
        final_segments, img_name, skeleton.shape,
        graph_stats, params['HV_SNAP_ANGLE_DEG'],
        img_out_dir / "line_segments.json"
    )
    logger.info(f"  → step3_overlay.png, line_segments.json 저장")

    elapsed = time.time() - t0
    stats = {
        'skeleton_source': skeleton_path.name,
        'skeleton_px': skeleton_px,
        'graph_nodes': graph_stats['num_nodes'],
        'graph_edges': graph_stats['num_edges'],
        'raw_segments': len(raw_segments),
        'final_segments': len(final_segments),
        'processing_time_ms': round(elapsed * 1000),
    }
    logger.info(f"  완료: {img_name} - {len(final_segments)}개 선분, {elapsed:.1f}초")

    return stats


# =============================================================================
# CLI 인자 파서
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="스켈레톤 직선화 및 좌표 추출 파이프라인 (GB1 개선 버전)"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="run 폴더에 추가할 선택적 태그 (예: --tag gb1_baseline)"
    )
    parser.add_argument(
        "--source-run", type=str, default=None,
        help="contour_preprocess 소스 run (기본: SOURCE_RUN 설정값)"
    )
    return parser.parse_args()


# =============================================================================
# 메인 실행
# =============================================================================

if __name__ == "__main__":
    args = parse_args()
    params = get_all_params()

    if args.source_run:
        params['SOURCE_RUN'] = args.source_run

    logger.info("=" * 70)
    logger.info("스켈레톤 직선화 및 좌표 추출 파이프라인 (GB1 개선 버전)")
    logger.info("=" * 70)
    logger.info(f"매개변수: {json.dumps(params, indent=2)}")

    # 소스 run 해석
    source_run_dir = resolve_source_run(params['SOURCE_RUN'])
    logger.info(f"소스 run: {source_run_dir.name}")

    # 스켈레톤 이미지 수집
    skeleton_images = find_skeleton_images(source_run_dir)
    if not skeleton_images:
        logger.error(f"스켈레톤 이미지가 없습니다: {source_run_dir}")
        sys.exit(1)
    logger.info(f"입력 이미지: {len(skeleton_images)}장")

    # run 폴더 생성
    run_dir, run_id, folder_name = create_run_folder(RUNS_DIR, params, args.tag)
    logger.info(f"출력 폴더: {run_dir}")
    logger.info("-" * 70)

    # 전체 처리
    total_start = time.time()
    all_results = {}

    for i, (img_name, skeleton_path) in enumerate(skeleton_images, 1):
        logger.info(f"[{i}/{len(skeleton_images)}] {img_name}")
        stats = process_single_image(img_name, skeleton_path, run_dir, params)
        if stats is not None:
            all_results[img_name] = stats

    total_time = time.time() - total_start

    # config.json 저장
    save_config(run_dir, run_id, folder_name, args.tag, params,
                source_run_dir.name, all_results, total_time)

    # 요약 출력
    logger.info("=" * 70)
    logger.info(f"전체 완료: {len(all_results)}장 처리, {total_time:.1f}초 소요")
    logger.info(f"결과 위치: {run_dir}")
    logger.info("-" * 40)
    for name, stats in all_results.items():
        logger.info(f"  {name}: {stats['final_segments']}개 선분 "
                     f"(그래프: {stats['graph_nodes']}노드, {stats['graph_edges']}에지)")
    logger.info("=" * 70)
