"""
skeleton_vectorize.py - 스켈레톤 직선화 및 좌표 추출 파이프라인

1px 두께 스켈레톤(step5_centerline.png)의 지그재그 픽셀을 깨끗한 직선 선분으로
변환하고, 각 선분의 (x1,y1,x2,y2) 픽셀 좌표를 추출합니다.

파이프라인:
  Stage 0: 그래프 추출 (픽셀 분류 → 교차점 클러스터링 → 에지 추적)
  Stage 1: Douglas-Peucker 단순화 (지그재그 → 직선 선분)
  Stage 2: 라인 정규화 (H/V 스냅 → 공선 병합 → 미세 제거)
  Stage 3: 내보내기 (line_segments.json + 시각화 PNG 4장)

사용법:
  python line_vectorize/skeleton_vectorize.py
  python line_vectorize/skeleton_vectorize.py --tag "test" --source-run latest

입력:
  contour_preprocess/runs/<source-run>/*/step5_centerline.png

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

# Stage 1: Douglas-Peucker 단순화
# 원래 픽셀 체인에서 최대 이만큼의 편차(px)를 허용합니다.
# 값이 클수록 더 단순한(직선에 가까운) 결과가 나옵니다.
DP_EPSILON = 2.0  # ← 수정 가능

# Stage 2: H/V 스냅 각도 임계값
# 수평/수직에서 ±이 각도(도) 이내인 선분을 완전한 H/V로 보정합니다.
HV_SNAP_ANGLE_DEG = 3.0  # ← 수정 가능

# Stage 2: 공선 병합 — 수직 거리 허용치
# 같은 방향의 두 선분이 이 거리(px) 이내이면 같은 라인으로 간주합니다.
COLLINEAR_DIST_TOL = 2.0  # ← 수정 가능

# Stage 2: 공선 병합 — 갭 허용치
# 같은 라인의 두 선분 사이 간격이 이 값(px) 이내이면 하나로 병합합니다.
COLLINEAR_GAP_TOL = 15.0  # ← 수정 가능

# Stage 2: 최소 선분 길이
# 이 길이(px) 미만의 선분은 노이즈로 간주하여 제거합니다.
MIN_SEGMENT_LENGTH = 5.0  # ← 수정 가능

# Stage 2: 교차점 대각선 제거 임계값
# 이 길이(px) 미만의 대각선(D) 선분은 교차점 아티팩트로 간주하여 제거합니다.
# 교차점 근처의 짧은 계단 전환 패턴을 정리하는 용도입니다.
JUNCTION_DIAG_MAX_LENGTH = 15.0  # ← 수정 가능

# 입력 소스 run 선택
# "latest" = contour_preprocess/runs/ 에서 가장 최근 run 사용
# 또는 폴더명 직접 지정 (예: "run_003_binary_fix_A500_T3_C5_V200_P10x3")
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
logger = logging.getLogger("SkeletonVectorize")

# 8방향 이웃 오프셋 (row, col)
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)]


# =============================================================================
# Stage 0: 그래프 추출
# =============================================================================

def classify_pixels(skeleton):
    """스켈레톤 픽셀을 끝점/체인/교차점으로 분류한다.

    Returns:
        neighbor_count: 각 픽셀의 8-연결 이웃 수 (스켈레톤 외 = 0)
        endpoints: (row, col) 배열 — 이웃 1개
        junctions: (row, col) 배열 — 이웃 3개+
    """
    binary = (skeleton > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D(binary, -1, kernel)
    neighbor_count = neighbor_count * binary  # 비-스켈레톤 픽셀은 0

    endpoints = np.argwhere((binary > 0) & (neighbor_count == 1))
    junctions = np.argwhere((binary > 0) & (neighbor_count >= 3))

    return neighbor_count, endpoints, junctions


def cluster_junctions(junctions, img_shape, skeleton):
    """인접 교차점 픽셀을 하나의 노드로 클러스터링한다.

    Returns:
        clusters: list of dicts, 각각 {
            'id': int,
            'center': (row, col),  # 중심 좌표 (반올림)
            'pixels': [(row, col), ...]  # 소속 픽셀
        }
    """
    if len(junctions) == 0:
        return []

    # 교차점 마스크 생성
    junc_mask = np.zeros(img_shape, dtype=np.uint8)
    for r, c in junctions:
        junc_mask[r, c] = 255

    # 교차점 영역 팽창: 인접 스켈레톤 픽셀을 흡수하여 교차점 근처의
    # 짧은 대각선 계단 패턴을 제거한다
    skeleton_binary = (skeleton > 0).astype(np.uint8) * 255
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    junc_dilated = cv2.dilate(junc_mask, dilate_kernel, iterations=1)
    # 팽창된 영역 중 실제 스켈레톤 픽셀만 교차점으로 편입
    junc_mask = cv2.bitwise_and(junc_dilated, skeleton_binary)

    # 연결 요소 분석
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
    """노드 맵을 구축한다. 각 스켈레톤 픽셀 → 노드 ID 또는 -1.

    노드 = 교차점 클러스터 + 끝점.
    교차점 클러스터: ID 0, 1, 2, ...
    끝점: 그 뒤에 이어서 번호 매김.

    Returns:
        node_map: 2D int32 배열 (노드 ID 또는 -1)
        nodes: list of dicts, 각각 {
            'id': int,
            'type': 'junction' | 'endpoint',
            'center': (row, col),
            'pixels': [(row, col), ...]
        }
    """
    node_map = np.full(img_shape, -1, dtype=np.int32)
    nodes = []
    node_id = 0

    # 교차점 클러스터 → 노드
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

    # 끝점 → 노드 (이미 교차점에 속하지 않은 것만)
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
    """노드 사이의 에지를 추적한다.

    각 노드의 경계 픽셀에서 출발하여 체인 픽셀(node_map == -1)을
    따라가다 다른 노드에 도달하면 에지로 기록한다.

    Returns:
        edges: list of dicts, 각각 {
            'start_node': int,
            'end_node': int,
            'pixels': [(row, col), ...]  # 순서 있는 좌표 체인
        }
    """
    binary = (skeleton > 0).astype(np.uint8)
    h, w = skeleton.shape
    visited = np.zeros_like(binary, dtype=np.uint8)
    edges = []

    # 각 노드에서 추적 시작
    for node in nodes:
        for pr, pc in node['pixels']:
            # 이 노드 픽셀의 이웃 중 체인 픽셀(node_map == -1) 찾기
            for dr, dc in NEIGHBOR_OFFSETS:
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < h and 0 <= nc < w and binary[nr, nc] > 0:
                    # 이미 방문한 체인 픽셀이면 건너뜀
                    if node_map[nr, nc] == -1 and visited[nr, nc]:
                        continue
                    # 바로 다른 노드에 인접한 경우 (노드-노드 직접 연결)
                    if node_map[nr, nc] >= 0 and node_map[nr, nc] != node['id']:
                        other_node_id = node_map[nr, nc]
                        # 중복 에지 방지: 작은 ID → 큰 ID만 기록
                        if node['id'] < other_node_id:
                            # 이미 같은 에지가 있는지 확인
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

                    # 체인 픽셀이면 추적 시작
                    if node_map[nr, nc] == -1 and not visited[nr, nc]:
                        chain = [(pr, pc)]  # 시작 노드 픽셀 포함
                        cr, cc = nr, nc
                        visited[cr, cc] = 1
                        chain.append((cr, cc))

                        # 체인 따라가기
                        found_end = False
                        while True:
                            next_found = False
                            for dr2, dc2 in NEIGHBOR_OFFSETS:
                                nr2, nc2 = cr + dr2, cc + dc2
                                if 0 <= nr2 < h and 0 <= nc2 < w and binary[nr2, nc2] > 0:
                                    if node_map[nr2, nc2] >= 0:
                                        # 시작 노드 자체의 픽셀이면 건너뜀
                                        # (짧은 체인이 시작점으로 되돌아가는 것 방지)
                                        if node_map[nr2, nc2] == node['id']:
                                            continue
                                        # 다른 노드에 도달
                                        chain.append((nr2, nc2))
                                        edges.append({
                                            'start_node': node['id'],
                                            'end_node': node_map[nr2, nc2],
                                            'pixels': chain
                                        })
                                        found_end = True
                                        break
                                    elif not visited[nr2, nc2]:
                                        # 다음 체인 픽셀
                                        visited[nr2, nc2] = 1
                                        chain.append((nr2, nc2))
                                        cr, cc = nr2, nc2
                                        next_found = True
                                        break
                            if found_end or not next_found:
                                break

    # 중복 에지 제거 (A→B와 B→A)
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
    """노드에 연결되지 않은 고립 루프를 탐지한다.

    Args:
        skeleton: 스켈레톤 이미지
        node_map: 노드 맵
        visited_from_trace: trace_edges에서 방문한 체인 픽셀 맵

    Returns:
        loops: list of dicts (에지와 같은 형식, start_node=end_node=-1)
    """
    binary = (skeleton > 0).astype(np.uint8)
    # 미방문 체인 픽셀만 추출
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
        # 순서대로 정렬 (시작점에서 8-연결 추적)
        ordered = _order_loop_pixels(pixels, unvisited)
        loops.append({
            'start_node': -1,
            'end_node': -1,
            'pixels': ordered
        })

    return loops


def _order_loop_pixels(pixels, mask):
    """루프 픽셀을 연결 순서로 정렬한다."""
    h, w = mask.shape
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


def stage0_extract_graph(skeleton):
    """Stage 0: 스켈레톤에서 그래프를 추출한다.

    Returns:
        nodes: 노드 리스트
        edges: 에지 리스트 (각 에지는 픽셀 좌표 체인 포함)
        stats: 통계 딕셔너리
    """
    logger.info("    [0-1] 픽셀 분류 (끝점/체인/교차점)")
    neighbor_count, endpoints, junctions = classify_pixels(skeleton)

    logger.info(f"    [0-2] 교차점 클러스터링 (교차점 픽셀: {len(junctions)}개)")
    junction_clusters = cluster_junctions(junctions, skeleton.shape, skeleton)

    logger.info(f"    [0-3] 노드 맵 구축 (클러스터: {len(junction_clusters)}, 끝점: {len(endpoints)})")
    node_map, nodes = build_node_map(endpoints, junction_clusters, skeleton.shape)

    logger.info(f"    [0-4] 에지 추적 (노드: {len(nodes)}개)")
    edges = trace_edges(skeleton, node_map, nodes)

    # 방문 맵 재구성 (고립 루프 탐지용)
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
    logger.info(f"    그래프: 노드 {len(nodes)}개 (교차점 {num_junctions}, 끝점 {num_endpoints}), "
                f"에지 {len(edges)}개")

    return nodes, edges, stats


# =============================================================================
# Stage 1: Douglas-Peucker 단순화
# =============================================================================

def stage1_simplify(edges, epsilon):
    """Stage 1: 각 에지의 픽셀 체인을 Douglas-Peucker로 단순화한다.

    Returns:
        segments: list of (x1, y1, x2, y2) 튜플
    """
    segments = []
    for edge in edges:
        pixels = edge['pixels']
        if len(pixels) < 2:
            continue

        # (row, col) → (x, y) = (col, row) 변환하여 OpenCV 형식으로
        pts = np.array([(c, r) for r, c in pixels], dtype=np.float32)
        pts = pts.reshape(-1, 1, 2)

        # Douglas-Peucker 단순화
        approx = cv2.approxPolyDP(pts, epsilon, closed=False)
        approx = approx.reshape(-1, 2)

        # 연속된 꼭짓점 쌍을 선분으로 변환
        for i in range(len(approx) - 1):
            x1, y1 = int(round(approx[i][0])), int(round(approx[i][1]))
            x2, y2 = int(round(approx[i + 1][0])), int(round(approx[i + 1][1]))
            segments.append((x1, y1, x2, y2))

    logger.info(f"    DP 단순화: 에지 {len(edges)}개 → 선분 {len(segments)}개 (epsilon={epsilon})")
    return segments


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
    # 수평: 0° ± snap 또는 180° ± snap
    if angle <= snap_angle or angle >= (180.0 - snap_angle):
        return 'H'
    # 수직: 90° ± snap
    if abs(angle - 90.0) <= snap_angle:
        return 'V'
    return 'D'


def hv_snap(segments, snap_angle_deg):
    """수평/수직에 가까운 선분을 정확한 H/V로 보정한다.

    Returns:
        snapped: list of (x1, y1, x2, y2)
    """
    snapped = []
    for seg in segments:
        x1, y1, x2, y2 = seg
        orient = _classify_orientation(seg, snap_angle_deg)

        if orient == 'H':
            # 수평 보정: y를 평균값으로 통일
            y_avg = int(round((y1 + y2) / 2.0))
            snapped.append((x1, y_avg, x2, y_avg))
        elif orient == 'V':
            # 수직 보정: x를 평균값으로 통일
            x_avg = int(round((x1 + x2) / 2.0))
            snapped.append((x_avg, y1, x_avg, y2))
        else:
            # 대각선: 보정 없음
            snapped.append(seg)

    h_count = sum(1 for s in snapped if _classify_orientation(s, snap_angle_deg) == 'H')
    v_count = sum(1 for s in snapped if _classify_orientation(s, snap_angle_deg) == 'V')
    d_count = len(snapped) - h_count - v_count
    logger.info(f"    H/V 스냅: H={h_count}, V={v_count}, D={d_count}")

    return snapped


def merge_collinear(segments, snap_angle_deg, dist_tol, gap_tol):
    """같은 방향, 같은 라인에 있는 선분을 하나로 병합한다.

    Returns:
        merged: list of (x1, y1, x2, y2)
    """
    # 방향별 분류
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

    # 수평 선분 병합: 같은 y + x 범위 겹침/근접
    merged.extend(_merge_hv_group(h_segs, axis='H', dist_tol=dist_tol, gap_tol=gap_tol))

    # 수직 선분 병합: 같은 x + y 범위 겹침/근접
    merged.extend(_merge_hv_group(v_segs, axis='V', dist_tol=dist_tol, gap_tol=gap_tol))

    # 대각선 병합
    merged.extend(_merge_diagonal_group(d_segs, dist_tol=dist_tol, gap_tol=gap_tol))

    logger.info(f"    공선 병합: {len(segments)}개 → {len(merged)}개")
    return merged


def _merge_hv_group(segs, axis, dist_tol, gap_tol):
    """수평 또는 수직 선분 그룹을 병합한다."""
    if not segs:
        return []

    if axis == 'H':
        # y좌표로 그룹화, x축 범위로 병합
        key_fn = lambda s: (s[1] + s[3]) / 2.0  # y 평균
        range_fn = lambda s: (min(s[0], s[2]), max(s[0], s[2]))  # x 범위
    else:
        # x좌표로 그룹화, y축 범위로 병합
        key_fn = lambda s: (s[0] + s[2]) / 2.0  # x 평균
        range_fn = lambda s: (min(s[1], s[3]), max(s[1], s[3]))  # y 범위

    # key값 기준 정렬
    sorted_segs = sorted(segs, key=key_fn)

    # 근접한 key값끼리 그룹화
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

    # 각 그룹 내에서 범위가 겹치거나 근접한 선분 병합
    result = []
    for group in groups:
        result.extend(_merge_overlapping_ranges(group, axis, range_fn, key_fn, gap_tol))

    return result


def _merge_overlapping_ranges(group, axis, range_fn, key_fn, gap_tol):
    """그룹 내 겹치거나 근접한 범위의 선분을 병합한다."""
    if not group:
        return []

    # 범위 기준 정렬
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
            # 겹침 또는 근접 → 병합
            cur_hi = max(cur_hi, hi)
            cur_keys.append(key_fn(seg))
        else:
            # 새 구간
            avg_key = int(round(sum(cur_keys) / len(cur_keys)))
            if axis == 'H':
                merged.append((int(round(cur_lo)), avg_key,
                               int(round(cur_hi)), avg_key))
            else:
                merged.append((avg_key, int(round(cur_lo)),
                               avg_key, int(round(cur_hi))))
            cur_lo, cur_hi = lo, hi
            cur_keys = [key_fn(seg)]

    # 마지막 구간
    avg_key = int(round(sum(cur_keys) / len(cur_keys)))
    if axis == 'H':
        merged.append((int(round(cur_lo)), avg_key,
                       int(round(cur_hi)), avg_key))
    else:
        merged.append((avg_key, int(round(cur_lo)),
                       avg_key, int(round(cur_hi))))

    return merged


def _merge_diagonal_group(segs, dist_tol, gap_tol):
    """대각선 선분을 병합한다 (각도 유사 + 거리 조건)."""
    if not segs:
        return []

    # 각도별 그룹화 (5° 이내)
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

    # 각 그룹 내에서 근접한 선분 병합
    result = []
    for group in groups:
        result.extend(_merge_diagonal_nearby(group, dist_tol, gap_tol))

    return result


def _point_to_line_dist(px, py, x1, y1, x2, y2):
    """점 (px, py)에서 선분 (x1,y1)-(x2,y2)이 이루는 직선까지의 거리."""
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

    # 주축 방향 프로젝션으로 병합
    # 간단히: 각 선분의 중점 간 거리가 (길이합/2 + gap_tol) 이내이고
    # 수직 거리가 dist_tol 이내이면 병합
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
                # 수직 거리 확인
                mx, my = (seg_j[0] + seg_j[2]) / 2, (seg_j[1] + seg_j[3]) / 2
                d = _point_to_line_dist(mx, my, *seg_i)
                if d <= dist_tol:
                    # 끝점 간 최소 거리 확인
                    endpoints_i = [(seg_i[0], seg_i[1]), (seg_i[2], seg_i[3])]
                    endpoints_j = [(seg_j[0], seg_j[1]), (seg_j[2], seg_j[3])]
                    min_gap = min(
                        math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
                        for a in endpoints_i for b in endpoints_j
                    )
                    combined_len = _segment_length(seg_i) + _segment_length(seg_j)
                    if min_gap <= combined_len / 2 + gap_tol:
                        # 병합: 4개 끝점 중 가장 먼 쌍을 새 선분으로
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
    """교차점 근처의 짧은 대각선 전환 선분을 제거한다.

    스켈레톤의 교차점에서는 수평/수직 벽이 만날 때 짧은 대각선 계단 패턴이
    발생한다. 이 짧은 D 선분을 제거하고, 이후 공선 병합에서 갭을 메운다.
    """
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


def stage2_regularize(segments, snap_angle_deg, dist_tol, gap_tol, min_length,
                      junction_diag_max_length):
    """Stage 2: 선분 정규화 (H/V 스냅 + 교차점 대각선 제거 + 공선 병합 + 미세 제거).

    Returns:
        regularized: list of (x1, y1, x2, y2)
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
    # 스켈레톤 배경 (어두운 회색)
    canvas = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
    canvas[skeleton > 0] = (60, 60, 60)

    # 에지: 다색
    edge_colors = _get_edge_colors(len(edges))
    for idx, edge in enumerate(edges):
        color = edge_colors[idx]
        pixels = edge['pixels']
        for r, c in pixels:
            if 0 <= r < canvas.shape[0] and 0 <= c < canvas.shape[1]:
                canvas[r, c] = color

    # 노드: 교차점=빨강, 끝점=초록
    for node in nodes:
        r, c = node['center']
        if node['type'] == 'junction':
            cv2.circle(canvas, (c, r), 3, (0, 0, 255), -1)  # 빨강
        else:
            cv2.circle(canvas, (c, r), 3, (0, 255, 0), -1)  # 초록

    cv2.imwrite(str(output_path), canvas)


def viz_step1_simplified(skeleton, segments, output_path):
    """step1_simplified.png: DP 단순화 결과 시각화."""
    canvas = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
    canvas[skeleton > 0] = (60, 60, 60)

    # 선분: 다색
    seg_colors = _get_edge_colors(len(segments))
    for idx, seg in enumerate(segments):
        x1, y1, x2, y2 = seg
        cv2.line(canvas, (x1, y1), (x2, y2), seg_colors[idx], 1, cv2.LINE_AA)

    # 꼭짓점: 흰색
    for seg in segments:
        x1, y1, x2, y2 = seg
        cv2.circle(canvas, (x1, y1), 2, (255, 255, 255), -1)
        cv2.circle(canvas, (x2, y2), 2, (255, 255, 255), -1)

    cv2.imwrite(str(output_path), canvas)


def viz_step2_regularized(segments, img_shape, snap_angle_deg, output_path):
    """step2_regularized.png: 정규화 최종 시각화 (검정 배경)."""
    h, w = img_shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # 방향별 색상: H=노랑, V=하늘, D=청록
    COLOR_H = (0, 255, 255)    # 노랑 (BGR)
    COLOR_V = (255, 200, 50)   # 하늘 (BGR)
    COLOR_D = (200, 200, 0)    # 청록 (BGR)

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

    # 방향별 색상: H=주황, V=파랑, D=청록
    COLOR_H = (0, 140, 255)    # 주황 (BGR)
    COLOR_V = (255, 100, 0)    # 파랑 (BGR)
    COLOR_D = (200, 200, 0)    # 청록 (BGR)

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
        "DP_EPSILON": DP_EPSILON,
        "HV_SNAP_ANGLE_DEG": HV_SNAP_ANGLE_DEG,
        "COLLINEAR_DIST_TOL": COLLINEAR_DIST_TOL,
        "COLLINEAR_GAP_TOL": COLLINEAR_GAP_TOL,
        "MIN_SEGMENT_LENGTH": MIN_SEGMENT_LENGTH,
        "JUNCTION_DIAG_MAX_LENGTH": JUNCTION_DIAG_MAX_LENGTH,
        "SOURCE_RUN": SOURCE_RUN,
    }


def build_param_summary(params):
    """매개변수를 폴더 이름용 약어 문자열로 변환한다."""
    return (
        f"E{params['DP_EPSILON']}"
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
    """소스 run 디렉토리에서 step5_centerline.png 파일을 찾는다."""
    images = []
    for subdir in sorted(source_run_dir.iterdir()):
        if subdir.is_dir():
            skeleton_path = subdir / "step5_centerline.png"
            if skeleton_path.exists():
                images.append((subdir.name, skeleton_path))
    return images


def save_config(run_dir, run_id, folder_name, tag, params, source_run,
                results, total_time):
    """config.json을 저장한다."""
    config = {
        "run_id": run_id,
        "run_folder": folder_name,
        "tag": tag,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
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
    logger.info(f"  스켈레톤: {skeleton.shape[1]}x{skeleton.shape[0]}, {skeleton_px}px")

    # ------------------------------------------------------------------
    # Stage 0: 그래프 추출
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 0] 그래프 추출")
    nodes, edges, graph_stats = stage0_extract_graph(skeleton)
    viz_step0_graph(skeleton, nodes, edges, img_out_dir / "step0_graph.png")
    logger.info(f"  → step0_graph.png 저장")

    # ------------------------------------------------------------------
    # Stage 1: Douglas-Peucker 단순화
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 1] Douglas-Peucker 단순화 (epsilon={params['DP_EPSILON']})")
    raw_segments = stage1_simplify(edges, params['DP_EPSILON'])
    viz_step1_simplified(skeleton, raw_segments, img_out_dir / "step1_simplified.png")
    logger.info(f"  → step1_simplified.png 저장")

    # ------------------------------------------------------------------
    # Stage 2: 라인 정규화
    # ------------------------------------------------------------------
    logger.info(f"  [Stage 2] 라인 정규화")
    final_segments = stage2_regularize(
        raw_segments,
        params['HV_SNAP_ANGLE_DEG'],
        params['COLLINEAR_DIST_TOL'],
        params['COLLINEAR_GAP_TOL'],
        params['MIN_SEGMENT_LENGTH'],
        params['JUNCTION_DIAG_MAX_LENGTH'],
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
        'skeleton_px': skeleton_px,
        'graph_nodes': graph_stats['num_nodes'],
        'graph_edges': graph_stats['num_edges'],
        'raw_segments': len(raw_segments),
        'final_segments': len(final_segments),
        'processing_time_ms': round(elapsed * 1000),
    }
    logger.info(f"  완료: {img_name} — {len(final_segments)}개 선분, {elapsed:.1f}초")

    return stats


# =============================================================================
# CLI 인자 파서
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="스켈레톤 직선화 및 좌표 추출 파이프라인"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="run 폴더에 추가할 선택적 태그 (예: --tag baseline)"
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

    # CLI에서 source-run 오버라이드
    if args.source_run:
        params['SOURCE_RUN'] = args.source_run

    logger.info("=" * 70)
    logger.info("스켈레톤 직선화 및 좌표 추출 파이프라인")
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
