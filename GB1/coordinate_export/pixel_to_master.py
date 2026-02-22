"""
pixel_to_master.py - 픽셀 좌표 -> mm 변환 + 최적화 파이프라인 (GB1)

Stage 3+4를 10단계로 세분화한 파이프라인.
각 단계별 알고리즘과 중간 결과를 JSON으로 저장하여 추적 가능.

파이프라인:
  Step 0: Calibration 로드 + 검증
          - 알고리즘: JSON 파싱 + 필수 필드 검증 + 스케일 불일치 진단
          - 출력: step0_calibration.json

  Step 1: 원본 선분 통계 분석
          - 알고리즘: 픽셀 공간 통계 (방향별 분류, 길이 분포, 공간 커버리지)
          - 출력: step1_raw_stats.json

  Step 2: 픽셀 -> mm 좌표 변환 (Raw)
          - 알고리즘: 선형 변환 + Y축 반전
            mm_x = (pixel_x - origin_x) * scale_x
            mm_y = (origin_y - pixel_y) * scale_y
          - 출력: step2_mm_raw.json

  Step 3: mm 좌표 반올림/정규화
          - 알고리즘: 지정 단위(mm)로 양자화 (기본 1mm 정수)
          - 출력: step3_mm_rounded.json

  Step 4: 중복 선분 제거 (Deduplication)
          - 알고리즘: Canonical Key Hashing (방향 정규화 + 허용 오차 양자화)
          - 출력: step4_deduplicated.json

  Step 5: 대각선 아티팩트 필터
          - 알고리즘: 2단계 - (A) 짧은 대각선 제거 + (B) 거의-H/V 스냅
          - 출력: step5_diagonal_filtered.json

  Step 6: 공선 선분 병합 (Collinear Merge)
          - 알고리즘: 축 정렬 1D 오버랩 병합
          - 출력: step6_collinear_merged.json

  Step 7: 구조 그리드 스냅 (Grid Snap)
          - 알고리즘: 캘리브레이션 그리드 라인 근접 좌표 정렬
          - 출력: step7_grid_snapped.json

  Step 8: 좌표 범위 검증 + 이상치 탐지
          - 알고리즘: 구조 치수 대비 범위 검사, 이상치(boundary 외) 플래그
          - 출력: step8_validated.json

  Step 9: 벽체 통계 분석 (mm 공간)
          - 알고리즘: mm 단위 길이 분포, 방향별 분포, 총 벽 길이, 공간 커버리지
          - 출력: step9_wall_stats.json

사용법:
  # 1) 전체 자동 캘리브레이션 (캘리브레이션 없는 도면에 bbox 기반 자동 생성)
  python coordinate_export/pixel_to_master.py --tag "auto_all"

  # 2) 이미지별 매핑 (수동+자동 혼합, 권장)
  python coordinate_export/pixel_to_master.py --calibration-map calibration/calibration_map.json --tag "map_v1"

  # 3) 단일 캘리브레이션 (모든 이미지에 동일 적용, 기존 호환)
  python coordinate_export/pixel_to_master.py --calibration calibration/digeut_1F_calibration.json --tag "single"

입력:
  line_vectorize/runs/<source-run>/*/line_segments.json
  coordinate_export/calibration/<calibration>.json

결과:
  coordinate_export/runs/run_XXX/
    |- config.json
    +- <이미지명>/
        |- step0_calibration.json
        |- step1_raw_stats.json
        |- step2_mm_raw.json
        |- step3_mm_rounded.json
        |- step4_deduplicated.json
        |- step5_diagonal_filtered.json
        |- step6_collinear_merged.json
        |- step7_grid_snapped.json
        |- step8_validated.json
        +- step9_wall_stats.json
"""

import json
import logging
import sys
import time
import math
import argparse
import platform
from pathlib import Path
from datetime import datetime

# 시각화 (선택적)
try:
    import matplotlib
    matplotlib.use('Agg')  # GUI 없이 파일 저장 전용
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# =============================================================================
# 경로 설정
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
GB1_DIR = SCRIPT_DIR.parent
LINE_VEC_RUNS_DIR = GB1_DIR / "line_vectorize" / "runs"
RUNS_DIR = SCRIPT_DIR / "runs"

# =============================================================================
# 사용자 설정 영역 (USER CONFIGURATION)
# =============================================================================

DEFAULT_LEVEL = "1F"
DEFAULT_WALL_HEIGHT = 2400      # mm
DEFAULT_WALL_THICKNESS = 200    # mm
DEFAULT_ROUND_TO = 1            # mm 반올림 단위 (1=정수, 10=10mm단위)
OUTLIER_MARGIN_MM = 500         # 구조 치수 대비 이상치 판정 마진 (mm)

# Step 4: 중복 제거 파라미터
DEDUP_TOL_MM = 2                # 중복 판정 허용 오차 (mm)

# Step 5: 대각선 필터 파라미터
DIAG_MIN_LENGTH_MM = 300        # 짧은 대각선 최소 길이 (mm) - 이보다 짧으면 제거
DIAG_SNAP_ANGLE_DEG = 20        # 거의-H/V 스냅 각도 (도) - 이내이면 H/V로 스냅

# Step 6: 공선 병합 파라미터
COLLINEAR_AXIS_TOL_MM = 20      # 공선 축 허용 오차 (mm) - 같은 축으로 간주
COLLINEAR_GAP_TOL_MM = 50       # 공선 갭 허용 오차 (mm) - 이내이면 병합

# Step 7: 그리드 스냅 파라미터
GRID_SNAP_TOL_MM = 100          # 그리드 스냅 거리 (mm) - 이내이면 그리드에 정렬

# Step 7.5: 벽체 연결 파라미터
HV_STRAIGHTEN_ANGLE_DEG = 5     # H/V 직선화 각도 임계값 (도) - 이내이면 완전 직선으로 스냅
ENDPOINT_CONNECT_TOL_MM = 200   # 끝점 연결 거리 허용 오차 (mm)
T_JUNCTION_PERP_TOL_MM = 50    # T-junction 수직 거리 허용 오차 (mm)

# Step 8: 최소 벽체 길이 필터 (검증 시 적용)
MIN_WALL_LENGTH_MM = 50         # 최소 벽체 길이 (mm) - 이보다 짧으면 노이즈로 제거

# Auto-Calibration 기본 스케일
DEFAULT_SCALE_MM_PER_PX = 8.6   # 자동 캘리브레이션 기본 mm/px (digeut 평균 기반)
AUTO_GRID_CLUSTER_TOL_MM = 200  # 그리드 클러스터링 허용 오차 (mm)

# =============================================================================
# 로거 설정
# =============================================================================

logger = logging.getLogger("pixel_to_master")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                        datefmt="%H:%M:%S"))
logger.addHandler(handler)


# =============================================================================
# 유틸리티
# =============================================================================

def save_json(data, path):
    """JSON 파일 저장 헬퍼."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def percentile(values, p):
    """간단한 백분위수 계산 (numpy 없이)."""
    if not values:
        return 0
    sorted_v = sorted(values)
    k = (len(sorted_v) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_v):
        return sorted_v[f]
    return sorted_v[f] + (k - f) * (sorted_v[c] - sorted_v[f])


def make_histogram(values, bin_edges):
    """값 목록을 bin_edges 기준으로 히스토그램화한다."""
    counts = [0] * (len(bin_edges) - 1)
    for v in values:
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] <= v < bin_edges[i + 1]:
                counts[i] += 1
                break
        else:
            if v >= bin_edges[-1]:
                counts[-1] += 1
    bins = []
    for i in range(len(bin_edges) - 1):
        label = f"{bin_edges[i]}-{bin_edges[i+1]}"
        bins.append({"range": label, "count": counts[i]})
    return bins


def classify_orientation(x1, y1, x2, y2, angle_threshold=5.0):
    """좌표에서 방향을 재분류한다 (H/V/D).

    angle_threshold: H/V 판정 각도 임계값 (도)
    """
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    if dx == 0 and dy == 0:
        return "D"
    angle = math.degrees(math.atan2(dy, dx))
    if angle <= angle_threshold or angle >= (90 - angle_threshold):
        if dx >= dy:
            return "H"
        else:
            return "V"
    return "D"


def seg_length(seg):
    """선분의 mm 길이를 계산한다."""
    mm = seg["mm_rounded"]
    return math.sqrt((mm["x2"] - mm["x1"])**2 + (mm["y2"] - mm["y1"])**2)


# =============================================================================
# Auto-Calibration (자동 캘리브레이션)
# =============================================================================

def cluster_1d(values, tolerance):
    """1D 값 클러스터링: tolerance 이내의 값을 그룹화하고 중심값 반환.

    알고리즘:
      - 정렬된 값을 순회하며 tolerance 이내이면 같은 클러스터로 묶음
      - 각 클러스터의 중심값(mean) 반환
      - 유의미한 클러스터만 반환 (최소 멤버 수 >= max(3, 전체의 2%))

    Args:
        values: 클러스터링할 값 목록
        tolerance: 같은 클러스터로 간주할 최대 거리 (mm)

    Returns:
        유의미한 클러스터의 중심값 목록 (정렬됨)
    """
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters = []
    current = [sorted_vals[0]]

    for v in sorted_vals[1:]:
        if v - current[-1] <= tolerance:
            current.append(v)
        else:
            clusters.append(current)
            current = [v]
    clusters.append(current)

    # 유의미한 클러스터만 (최소 3개 멤버 또는 전체의 2%)
    min_members = max(3, int(len(values) * 0.02))
    centroids = []
    for c in clusters:
        if len(c) >= min_members:
            centroid = round(sum(c) / len(c))
            centroids.append(centroid)

    return sorted(centroids)


def detect_grid_lines(segments, origin_x, origin_y, scale_x, scale_y,
                      cluster_tol_mm=None):
    """선분 끝점 클러스터링으로 구조 그리드 라인을 자동 감지한다.

    알고리즘:
      1. 각 선분을 mm로 변환
      2. H 선분(dx >> dy)의 y좌표 수집 → Y 그리드 후보
      3. V 선분(dy >> dx)의 x좌표 수집 → X 그리드 후보
      4. 1D 클러스터링으로 그리드 라인 추출

    Args:
        segments: line_segments 리스트 (px 좌표, id/x1/y1/x2/y2)
        origin_x, origin_y: 원점 (px)
        scale_x, scale_y: mm/px 스케일
        cluster_tol_mm: 클러스터 허용 오차 (mm), None이면 AUTO_GRID_CLUSTER_TOL_MM

    Returns:
        (grid_x_mm, grid_y_mm) 튜플
    """
    tol = cluster_tol_mm or AUTO_GRID_CLUSTER_TOL_MM
    h_y_coords = []
    v_x_coords = []

    for seg in segments:
        mm_x1 = (seg["x1"] - origin_x) * scale_x
        mm_y1 = (origin_y - seg["y1"]) * scale_y
        mm_x2 = (seg["x2"] - origin_x) * scale_x
        mm_y2 = (origin_y - seg["y2"]) * scale_y

        dx = abs(mm_x2 - mm_x1)
        dy = abs(mm_y2 - mm_y1)
        length = math.sqrt(dx * dx + dy * dy)

        if length < 50:  # 너무 짧은 선분 무시
            continue

        # H 선분: dy가 매우 작음
        if dx > 0 and dy / max(dx, 1) < 0.1:
            avg_y = (mm_y1 + mm_y2) / 2
            h_y_coords.append(avg_y)
        # V 선분: dx가 매우 작음
        elif dy > 0 and dx / max(dy, 1) < 0.1:
            avg_x = (mm_x1 + mm_x2) / 2
            v_x_coords.append(avg_x)

    grid_x = cluster_1d(v_x_coords, tol)
    grid_y = cluster_1d(h_y_coords, tol)

    return grid_x, grid_y


def auto_calibrate(segments_data, scale_mm_per_px=None):
    """line_segments 바운딩 박스에서 자동 캘리브레이션을 생성한다.

    알고리즘:
      1. 모든 선분 끝점의 바운딩 박스 계산
      2. Origin = 바운딩 박스 좌하단 (image 좌표에서 x_min, y_max)
      3. Scale = 제공된 값 또는 기본값 (8.6 mm/px)
      4. Structural dimensions = bbox_extent * scale
      5. Grid = 선분 끝점 클러스터링으로 자동 감지
      6. 그리드에 boundary(0, max) 추가

    Args:
        segments_data: line_segments.json 전체 데이터
        scale_mm_per_px: mm/px 스케일 (None이면 DEFAULT_SCALE_MM_PER_PX 사용)

    Returns:
        calibration dict (step0_load_calibration과 동일한 형식)
    """
    segments = segments_data.get("line_segments", [])
    if not segments:
        raise ValueError("선분이 없어 자동 캘리브레이션 불가")

    all_x = []
    all_y = []
    for seg in segments:
        all_x.extend([seg["x1"], seg["x2"]])
        all_y.extend([seg["y1"], seg["y2"]])

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)

    width_px = x_max - x_min
    height_px = y_max - y_min

    # Origin: 바운딩 박스 좌하단 (이미지 좌표)
    origin_px_x = x_min
    origin_px_y = y_max  # 이미지에서 y가 큰 쪽 = 건축에서 아래

    # Scale
    scale = scale_mm_per_px or DEFAULT_SCALE_MM_PER_PX
    scale_x = scale
    scale_y = scale

    # Structural dimensions
    width_mm = round(width_px * scale_x)
    height_mm = round(height_px * scale_y)

    # Grid 자동 감지
    grid_x, grid_y = detect_grid_lines(
        segments, origin_px_x, origin_px_y, scale_x, scale_y
    )

    # Boundary 추가: 0과 최대값
    if not grid_x or grid_x[0] > 100:
        grid_x = [0] + grid_x
    if not grid_x or grid_x[-1] < width_mm - 100:
        grid_x = grid_x + [width_mm]

    if not grid_y or grid_y[0] > 100:
        grid_y = [0] + grid_y
    if not grid_y or grid_y[-1] < height_mm - 100:
        grid_y = grid_y + [height_mm]

    calib = {
        "origin_px_x": origin_px_x,
        "origin_px_y": origin_px_y,
        "mm_per_pixel_x": scale_x,
        "mm_per_pixel_y": scale_y,
        "structural_dimensions": {
            "width_mm": float(width_mm),
            "height_mm": float(height_mm),
        },
        "scale_discrepancy_percent": 0.0,
        "grid_x_mm": [float(g) for g in grid_x],
        "grid_y_mm": [float(g) for g in grid_y],
        "auto_calibrated": True,
        "bbox_px": {
            "x_min": x_min, "x_max": x_max,
            "y_min": y_min, "y_max": y_max,
            "width_px": width_px, "height_px": height_px,
        },
    }

    return calib


# =============================================================================
# Step 0: Calibration 로드 + 검증
# =============================================================================

def step0_load_calibration(calib_path, out_dir):
    """calibration.json을 로드하고 필수 필드를 검증한다.

    알고리즘:
      - JSON 파싱
      - 필수 필드 존재 검증 (origin_px, scale)
      - X/Y 스케일 불일치율 계산
      - mm/px 스케일 의미 분석

    출력: step0_calibration.json
    """
    logger.info("  [Step 0] Calibration 로드 + 검증")
    logger.info("    알고리즘: JSON 파싱 + 필수 필드 검증 + 스케일 불일치 진단")

    with open(calib_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    calib = raw_data.get("calibration")
    if calib is None:
        raise ValueError(f"calibration.json에 'calibration' 키가 없습니다")

    origin_px = calib.get("origin_px")
    scale = calib.get("scale")
    if origin_px is None or scale is None:
        raise ValueError(f"calibration.json에 origin_px 또는 scale이 없습니다")

    for key in ["x", "y"]:
        if key not in origin_px:
            raise ValueError(f"origin_px에 '{key}'가 없습니다")
    for key in ["mm_per_pixel_x", "mm_per_pixel_y"]:
        if key not in scale:
            raise ValueError(f"scale에 '{key}'가 없습니다")

    validation = raw_data.get("validation", {})
    discrepancy = validation.get("scale_discrepancy_percent", 0)
    dims = calib.get("structural_dimensions", {})

    # 파싱된 캘리브레이션 데이터
    parsed = {
        "origin_px_x": origin_px["x"],
        "origin_px_y": origin_px["y"],
        "mm_per_pixel_x": scale["mm_per_pixel_x"],
        "mm_per_pixel_y": scale["mm_per_pixel_y"],
        "structural_dimensions": dims,
        "scale_discrepancy_percent": discrepancy,
        "grid_x_mm": calib.get("grid_x_mm", []),
        "grid_y_mm": calib.get("grid_y_mm", []),
    }

    # 스케일 의미 분석
    avg_scale = (parsed["mm_per_pixel_x"] + parsed["mm_per_pixel_y"]) / 2
    scale_analysis = {
        "avg_mm_per_pixel": round(avg_scale, 4),
        "1px_equals_mm": round(avg_scale, 2),
        "1m_equals_px": round(1000.0 / avg_scale, 1),
        "scale_ratio_approx": f"1:{round(avg_scale)}",
    }

    # 검증 결과
    validation_result = {
        "origin_valid": True,
        "scale_valid": parsed["mm_per_pixel_x"] > 0 and parsed["mm_per_pixel_y"] > 0,
        "scale_discrepancy_percent": discrepancy,
        "scale_discrepancy_ok": discrepancy <= 5.0,
        "has_structural_dimensions": bool(dims),
        "has_grid_data": bool(parsed["grid_x_mm"]) and bool(parsed["grid_y_mm"]),
    }

    if discrepancy > 5.0:
        logger.warning(f"    스케일 X/Y 불일치: {discrepancy:.2f}% (>5%)")

    # step0 출력 저장
    step0_output = {
        "step": 0,
        "name": "Calibration 로드 + 검증",
        "algorithm": "JSON 파싱 + 필수 필드 검증 + 스케일 불일치 진단",
        "source_file": str(calib_path.name),
        "calibration": parsed,
        "scale_analysis": scale_analysis,
        "validation": validation_result,
    }
    save_json(step0_output, out_dir / "step0_calibration.json")

    logger.info(f"    원점(px): ({parsed['origin_px_x']}, {parsed['origin_px_y']})")
    logger.info(f"    스케일: X={parsed['mm_per_pixel_x']:.4f}, Y={parsed['mm_per_pixel_y']:.4f} mm/px")
    logger.info(f"    1px = {scale_analysis['1px_equals_mm']}mm, "
                f"1m = {scale_analysis['1m_equals_px']}px")
    if dims:
        logger.info(f"    구조 치수: {dims.get('width_mm', '?')} x {dims.get('height_mm', '?')} mm")
    logger.info(f"    -> step0_calibration.json 저장")

    return parsed


# =============================================================================
# Step 1: 원본 선분 통계 분석
# =============================================================================

def step1_raw_stats(segments_data, out_dir):
    """원본 픽셀 선분의 통계를 분석한다.

    알고리즘:
      - 방향별 분류 (H/V/D) 및 비율 계산
      - 픽셀 길이 분포 (min, max, mean, median, P25, P75)
      - 길이 히스토그램 (구간별 개수)
      - 픽셀 공간 바운딩 박스

    출력: step1_raw_stats.json
    """
    logger.info("  [Step 1] 원본 선분 통계 분석")
    logger.info("    알고리즘: 방향별 분류 + 길이 분포 + 공간 커버리지 (px)")

    segments = segments_data.get("line_segments", [])
    num_segs = len(segments)

    # 방향별 분류
    orientation_counts = {"H": 0, "V": 0, "D": 0}
    lengths_px = []
    all_x = []
    all_y = []

    for seg in segments:
        ori = seg.get("orientation", "D")
        orientation_counts[ori] = orientation_counts.get(ori, 0) + 1
        lengths_px.append(seg.get("length_px", 0))
        all_x.extend([seg["x1"], seg["x2"]])
        all_y.extend([seg["y1"], seg["y2"]])

    # 길이 통계
    if lengths_px:
        length_stats = {
            "min": round(min(lengths_px), 1),
            "max": round(max(lengths_px), 1),
            "mean": round(sum(lengths_px) / len(lengths_px), 1),
            "median": round(percentile(lengths_px, 50), 1),
            "p25": round(percentile(lengths_px, 25), 1),
            "p75": round(percentile(lengths_px, 75), 1),
            "total_length_px": round(sum(lengths_px), 1),
        }
    else:
        length_stats = {}

    # 길이 히스토그램
    length_histogram = make_histogram(lengths_px, [0, 10, 20, 50, 100, 200, 500, 1000, 5000])

    # 바운딩 박스
    if all_x and all_y:
        bbox = {
            "x_min": min(all_x), "x_max": max(all_x),
            "y_min": min(all_y), "y_max": max(all_y),
            "width_px": max(all_x) - min(all_x),
            "height_px": max(all_y) - min(all_y),
        }
    else:
        bbox = {}

    step1_output = {
        "step": 1,
        "name": "원본 선분 통계 분석",
        "algorithm": "방향별 분류(H/V/D) + 길이 분포(min/max/mean/median) + 공간 바운딩 박스",
        "image_name": segments_data.get("image_name", ""),
        "image_size": segments_data.get("image_size", {}),
        "graph_stats": segments_data.get("graph_stats", {}),
        "total_segments": num_segs,
        "orientation_distribution": {
            "H_horizontal": orientation_counts.get("H", 0),
            "V_vertical": orientation_counts.get("V", 0),
            "D_diagonal": orientation_counts.get("D", 0),
            "H_ratio": round(orientation_counts.get("H", 0) / max(num_segs, 1) * 100, 1),
            "V_ratio": round(orientation_counts.get("V", 0) / max(num_segs, 1) * 100, 1),
            "D_ratio": round(orientation_counts.get("D", 0) / max(num_segs, 1) * 100, 1),
        },
        "length_stats_px": length_stats,
        "length_histogram_px": length_histogram,
        "bounding_box_px": bbox,
    }
    save_json(step1_output, out_dir / "step1_raw_stats.json")

    logger.info(f"    선분 {num_segs}개: "
                f"H={orientation_counts.get('H',0)}, "
                f"V={orientation_counts.get('V',0)}, "
                f"D={orientation_counts.get('D',0)}")
    logger.info(f"    길이(px): min={length_stats.get('min',0)}, "
                f"max={length_stats.get('max',0)}, "
                f"mean={length_stats.get('mean',0)}")
    logger.info(f"    커버리지(px): {bbox.get('width_px',0)} x {bbox.get('height_px',0)}")
    logger.info(f"    -> step1_raw_stats.json 저장")

    return segments


# =============================================================================
# Step 2: 픽셀 -> mm 좌표 변환 (Raw)
# =============================================================================

def step2_convert_to_mm(segments, calib, out_dir):
    """각 선분의 픽셀 좌표를 mm 좌표로 변환한다 (반올림 전).

    알고리즘:
      - 선형 변환 (affine transform):
        mm_x = (pixel_x - origin_px.x) * mm_per_pixel_x
        mm_y = (origin_px.y - pixel_y) * mm_per_pixel_y   <-- Y축 반전
      - Y축 반전 이유: 이미지 좌표는 상단=0, 건축 좌표는 하단=0

    출력: step2_mm_raw.json (모든 선분의 raw float mm 좌표)
    """
    logger.info("  [Step 2] 픽셀 -> mm 좌표 변환 (Raw)")
    logger.info("    알고리즘: mm_x = (px_x - origin_x) * scale_x")
    logger.info("              mm_y = (origin_y - px_y) * scale_y  [Y축 반전]")

    ox = calib["origin_px_x"]
    oy = calib["origin_px_y"]
    sx = calib["mm_per_pixel_x"]
    sy = calib["mm_per_pixel_y"]

    converted = []
    for seg in segments:
        mm_x1 = (seg["x1"] - ox) * sx
        mm_y1 = (oy - seg["y1"]) * sy
        mm_x2 = (seg["x2"] - ox) * sx
        mm_y2 = (oy - seg["y2"]) * sy

        length_mm = math.sqrt((mm_x2 - mm_x1)**2 + (mm_y2 - mm_y1)**2)

        converted.append({
            "id": seg["id"],
            "px": {"x1": seg["x1"], "y1": seg["y1"],
                   "x2": seg["x2"], "y2": seg["y2"]},
            "mm_raw": {
                "x1": round(mm_x1, 2), "y1": round(mm_y1, 2),
                "x2": round(mm_x2, 2), "y2": round(mm_y2, 2),
            },
            "length_mm_raw": round(length_mm, 2),
            "orientation": seg.get("orientation", "D"),
        })

    # 변환 전후 비교 샘플 (처음 5개)
    samples = []
    for seg in converted[:5]:
        samples.append({
            "id": seg["id"],
            "before_px": seg["px"],
            "after_mm": seg["mm_raw"],
            "length_mm": seg["length_mm_raw"],
        })

    step2_output = {
        "step": 2,
        "name": "픽셀 -> mm 좌표 변환 (Raw)",
        "algorithm": {
            "method": "Linear affine transform with Y-axis inversion",
            "formula_x": f"mm_x = (pixel_x - {ox}) * {sx}",
            "formula_y": f"mm_y = ({oy} - pixel_y) * {sy}",
            "y_inversion_reason": "이미지 좌표(상단=0) -> 건축 좌표(하단=0) 변환",
        },
        "total_segments": len(converted),
        "conversion_samples": samples,
        "segments": converted,
    }
    save_json(step2_output, out_dir / "step2_mm_raw.json")

    logger.info(f"    {len(converted)}개 선분 변환 완료 (raw float mm)")
    if samples:
        s = samples[0]
        logger.info(f"    예시: {s['id']} px({s['before_px']['x1']},{s['before_px']['y1']})->"
                     f"mm({s['after_mm']['x1']},{s['after_mm']['y1']})")
    logger.info(f"    -> step2_mm_raw.json 저장")

    return converted


# =============================================================================
# Step 3: mm 좌표 반올림/정규화
# =============================================================================

def step3_round_mm(converted, round_to, out_dir):
    """mm 좌표를 지정 단위로 반올림/양자화한다.

    알고리즘:
      - 양자화(Quantization): round(mm / unit) * unit
      - 예: round_to=1 -> 정수 mm, round_to=10 -> 10mm 단위
      - 반올림으로 인한 좌표 변동량(drift) 계산

    출력: step3_mm_rounded.json (반올림된 정수 mm 좌표)
    """
    logger.info(f"  [Step 3] mm 좌표 반올림/정규화 (단위: {round_to}mm)")
    logger.info(f"    알고리즘: round(mm / {round_to}) * {round_to} (양자화)")

    rounded = []
    drifts = []  # 반올림 전후 차이

    for seg in converted:
        raw = seg["mm_raw"]

        if round_to > 0:
            rx1 = round(raw["x1"] / round_to) * round_to
            ry1 = round(raw["y1"] / round_to) * round_to
            rx2 = round(raw["x2"] / round_to) * round_to
            ry2 = round(raw["y2"] / round_to) * round_to
        else:
            rx1, ry1 = raw["x1"], raw["y1"]
            rx2, ry2 = raw["x2"], raw["y2"]

        # 반올림 변동량
        drift = math.sqrt((rx1 - raw["x1"])**2 + (ry1 - raw["y1"])**2 +
                           (rx2 - raw["x2"])**2 + (ry2 - raw["y2"])**2) / 2
        drifts.append(drift)

        length_mm = math.sqrt((rx2 - rx1)**2 + (ry2 - ry1)**2)

        rounded.append({
            "id": seg["id"],
            "mm_raw": seg["mm_raw"],
            "mm_rounded": {"x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2},
            "length_mm": round(length_mm, 1),
            "drift_mm": round(drift, 2),
            "orientation": seg["orientation"],
        })

    # 변동량 통계
    if drifts:
        drift_stats = {
            "min": round(min(drifts), 2),
            "max": round(max(drifts), 2),
            "mean": round(sum(drifts) / len(drifts), 2),
            "median": round(percentile(drifts, 50), 2),
        }
    else:
        drift_stats = {}

    step3_output = {
        "step": 3,
        "name": "mm 좌표 반올림/정규화",
        "algorithm": {
            "method": f"Quantization to {round_to}mm grid",
            "formula": f"rounded = round(raw_mm / {round_to}) * {round_to}",
            "purpose": "부동소수점 -> 정수 mm 변환 (BIM 호환)",
        },
        "round_to_mm": round_to,
        "total_segments": len(rounded),
        "drift_stats_mm": drift_stats,
        "segments": rounded,
    }
    save_json(step3_output, out_dir / "step3_mm_rounded.json")

    logger.info(f"    {len(rounded)}개 선분 반올림 완료")
    logger.info(f"    반올림 변동량: mean={drift_stats.get('mean',0)}mm, "
                f"max={drift_stats.get('max',0)}mm")
    logger.info(f"    -> step3_mm_rounded.json 저장")

    return rounded


# =============================================================================
# Step 4: 중복 선분 제거 (Deduplication) - NEW
# =============================================================================

def step4_deduplicate(rounded, out_dir):
    """중복 선분을 Canonical Key Hashing으로 제거한다.

    알고리즘:
      1. 방향 정규화: 각 선분의 두 끝점을 정렬하여 방향 독립적인 표현 생성
         - (x1,y1)-(x2,y2)와 (x2,y2)-(x1,y1)이 같은 키를 갖도록
         - 정렬 기준: x 좌표 우선, x 같으면 y 좌표
      2. 허용 오차 양자화: 각 좌표를 DEDUP_TOL_MM 단위로 양자화
         - quantized = round(coord / tol) * tol
         - 미세한 좌표 차이(1-2mm)를 같은 선분으로 취급
      3. 해시 키 생성: (qx1, qy1, qx2, qy2) 튜플을 키로 사용
      4. 그룹핑: 같은 키를 가진 선분들을 그룹화
      5. 대표 선택: 각 그룹에서 첫 번째(원본) 선분을 대표로 선택

    허용 오차 근거:
      - 1mm 반올림 후 좌표가 정수이므로, tol=2mm이면 1mm 차이 허용
      - 벡터화 과정에서 같은 벽의 양쪽 에지가 1-2px 차이로 추출될 수 있음

    출력: step4_deduplicated.json
    """
    logger.info(f"  [Step 4] 중복 선분 제거 (Deduplication)")
    logger.info(f"    알고리즘: Canonical Key Hashing (tol={DEDUP_TOL_MM}mm)")

    tol = DEDUP_TOL_MM

    def canonical_key(seg):
        mm = seg["mm_rounded"]
        # 양자화
        qx1 = round(mm["x1"] / tol) * tol
        qy1 = round(mm["y1"] / tol) * tol
        qx2 = round(mm["x2"] / tol) * tol
        qy2 = round(mm["y2"] / tol) * tol
        # 방향 정규화: 끝점을 정렬하여 동일한 선분이 같은 키를 갖도록
        p1 = (qx1, qy1)
        p2 = (qx2, qy2)
        if p1 > p2:
            p1, p2 = p2, p1
        return (p1[0], p1[1], p2[0], p2[1])

    # 그룹핑
    groups = {}
    for seg in rounded:
        key = canonical_key(seg)
        if key not in groups:
            groups[key] = []
        groups[key].append(seg)

    # 대표 선택 + 중복 기록
    deduplicated = []
    duplicate_groups = []
    total_duplicates_removed = 0

    for key, group in groups.items():
        # 첫 번째를 대표로 선택
        representative = group[0]
        deduplicated.append({
            "id": representative["id"],
            "mm_rounded": representative["mm_rounded"],
            "length_mm": representative["length_mm"],
            "orientation": representative["orientation"],
        })

        if len(group) > 1:
            total_duplicates_removed += len(group) - 1
            duplicate_groups.append({
                "canonical_key": list(key),
                "kept": representative["id"],
                "removed": [s["id"] for s in group[1:]],
                "count": len(group),
            })

    # ID 순으로 정렬 (안정적 출력)
    deduplicated.sort(key=lambda s: s["id"])

    step4_output = {
        "step": 4,
        "name": "중복 선분 제거 (Deduplication)",
        "algorithm": {
            "method": "Canonical Key Hashing",
            "tolerance_mm": DEDUP_TOL_MM,
            "steps": [
                "1. 방향 정규화: 끝점 정렬 (x 우선, y 차순)",
                f"2. 허용 오차 양자화: round(coord / {tol}) * {tol}",
                "3. 해시 키: (qx1, qy1, qx2, qy2) 튜플",
                "4. 그룹 내 첫 번째 선분을 대표로 선택",
            ],
        },
        "input_count": len(rounded),
        "output_count": len(deduplicated),
        "duplicates_removed": total_duplicates_removed,
        "duplicate_ratio_percent": round(total_duplicates_removed / max(len(rounded), 1) * 100, 1),
        "duplicate_groups": duplicate_groups,
        "segments": deduplicated,
    }
    save_json(step4_output, out_dir / "step4_deduplicated.json")

    logger.info(f"    입력: {len(rounded)}개 -> 출력: {len(deduplicated)}개")
    logger.info(f"    중복 제거: {total_duplicates_removed}개 "
                f"({step4_output['duplicate_ratio_percent']}%)")
    if duplicate_groups:
        logger.info(f"    중복 그룹: {len(duplicate_groups)}개")
    logger.info(f"    -> step4_deduplicated.json 저장")

    return deduplicated


# =============================================================================
# Step 5: 대각선 아티팩트 필터 - NEW
# =============================================================================

def step5_diagonal_filter(segments, out_dir):
    """대각선 아티팩트를 2단계로 필터링한다.

    알고리즘 (2단계):

      Stage A - 짧은 대각선 제거 (Short Diagonal Pruning):
        - 대각선(D) 선분 중 길이 < DIAG_MIN_LENGTH_MM인 것을 제거
        - 근거: 건축 도면에서 벽은 거의 항상 수평/수직
        - 짧은 대각선은 래스터->벡터 변환의 계단 아티팩트일 가능성 높음
        - 단, 긴 대각선은 실제 경사벽일 수 있으므로 보존

      Stage B - 거의-H/V 스냅 (Near-H/V Snap):
        - 남은 대각선 중 각도가 거의 수평/수직인 것을 스냅
        - H 스냅: 각도 < DIAG_SNAP_ANGLE_DEG 또는 > (180-DIAG_SNAP_ANGLE_DEG)
          -> y1 = y2 = (y1+y2)/2 로 스냅
        - V 스냅: |각도 - 90| < DIAG_SNAP_ANGLE_DEG
          -> x1 = x2 = (x1+x2)/2 로 스냅

    출력: step5_diagonal_filtered.json
    """
    logger.info(f"  [Step 5] 대각선 아티팩트 필터")
    logger.info(f"    알고리즘: (A) 짧은 대각선 제거 (<{DIAG_MIN_LENGTH_MM}mm) "
                f"+ (B) 거의-H/V 스냅 ({DIAG_SNAP_ANGLE_DEG}도)")

    snap_angle = DIAG_SNAP_ANGLE_DEG
    min_len = DIAG_MIN_LENGTH_MM

    # 분류
    kept = []           # H/V는 그대로 통과
    pruned = []         # 제거된 짧은 대각선
    snapped = []        # H/V로 스냅된 대각선
    long_diag_kept = [] # 스냅 안 된 긴 대각선

    for seg in segments:
        ori = seg["orientation"]
        mm = seg["mm_rounded"]

        if ori != "D":
            # H/V 선분은 그대로 통과
            kept.append(seg.copy())
            continue

        length = seg["length_mm"]

        # Stage A: 짧은 대각선 제거
        if length < min_len:
            pruned.append({
                "id": seg["id"],
                "mm_rounded": mm,
                "length_mm": length,
                "reason": f"short diagonal (length={length}mm < {min_len}mm)",
            })
            continue

        # Stage B: 거의-H/V 스냅 시도
        dx = mm["x2"] - mm["x1"]
        dy = mm["y2"] - mm["y1"]
        angle = math.degrees(math.atan2(abs(dy), abs(dx)))  # 0~90도

        if angle <= snap_angle:
            # 거의 수평 -> H로 스냅
            avg_y = round((mm["y1"] + mm["y2"]) / 2)
            new_seg = seg.copy()
            new_seg["mm_rounded"] = {
                "x1": mm["x1"], "y1": avg_y,
                "x2": mm["x2"], "y2": avg_y,
            }
            new_seg["length_mm"] = round(abs(mm["x2"] - mm["x1"]), 1)
            new_seg["orientation"] = "H"
            kept.append(new_seg)
            snapped.append({
                "id": seg["id"],
                "original_angle": round(angle, 1),
                "snap_direction": "H",
                "before": mm,
                "after": new_seg["mm_rounded"],
            })
        elif angle >= (90 - snap_angle):
            # 거의 수직 -> V로 스냅
            avg_x = round((mm["x1"] + mm["x2"]) / 2)
            new_seg = seg.copy()
            new_seg["mm_rounded"] = {
                "x1": avg_x, "y1": mm["y1"],
                "x2": avg_x, "y2": mm["y2"],
            }
            new_seg["length_mm"] = round(abs(mm["y2"] - mm["y1"]), 1)
            new_seg["orientation"] = "V"
            kept.append(new_seg)
            snapped.append({
                "id": seg["id"],
                "original_angle": round(angle, 1),
                "snap_direction": "V",
                "before": mm,
                "after": new_seg["mm_rounded"],
            })
        else:
            # 실제 대각선 -> 유지
            kept.append(seg.copy())
            long_diag_kept.append({
                "id": seg["id"],
                "angle": round(angle, 1),
                "length_mm": length,
            })

    # 방향 재분류 통계
    new_counts = {"H": 0, "V": 0, "D": 0}
    for seg in kept:
        new_counts[seg["orientation"]] = new_counts.get(seg["orientation"], 0) + 1

    step5_output = {
        "step": 5,
        "name": "대각선 아티팩트 필터",
        "algorithm": {
            "method": "2-stage: Short Diagonal Pruning + Near-H/V Snap",
            "stage_A": {
                "name": "짧은 대각선 제거",
                "threshold_mm": DIAG_MIN_LENGTH_MM,
                "rule": f"대각선(D) && length < {min_len}mm -> 제거",
            },
            "stage_B": {
                "name": "거의-H/V 스냅",
                "snap_angle_deg": DIAG_SNAP_ANGLE_DEG,
                "rule_H": f"angle <= {snap_angle}도 -> y1=y2=avg(y1,y2)",
                "rule_V": f"angle >= {90-snap_angle}도 -> x1=x2=avg(x1,x2)",
            },
        },
        "input_count": len(segments),
        "output_count": len(kept),
        "stage_A_pruned": len(pruned),
        "stage_B_snapped": len(snapped),
        "remaining_diagonals": len(long_diag_kept),
        "pruned_details": pruned,
        "snapped_details": snapped,
        "remaining_diagonal_details": long_diag_kept,
        "output_orientation": {
            "H": new_counts.get("H", 0),
            "V": new_counts.get("V", 0),
            "D": new_counts.get("D", 0),
        },
        "segments": kept,
    }
    save_json(step5_output, out_dir / "step5_diagonal_filtered.json")

    logger.info(f"    입력: {len(segments)}개 -> 출력: {len(kept)}개")
    logger.info(f"    Stage A (짧은 D 제거): {len(pruned)}개 제거")
    logger.info(f"    Stage B (거의-H/V 스냅): {len(snapped)}개 스냅")
    logger.info(f"    남은 대각선: {len(long_diag_kept)}개 (실제 경사벽)")
    logger.info(f"    방향 분포: H={new_counts.get('H',0)}, "
                f"V={new_counts.get('V',0)}, D={new_counts.get('D',0)}")
    logger.info(f"    -> step5_diagonal_filtered.json 저장")

    return kept


# =============================================================================
# Step 6: 공선 선분 병합 (Collinear Merge) - NEW
# =============================================================================

def step6_collinear_merge(segments, out_dir):
    """같은 축 위의 선분을 정렬 + 병합한다.

    알고리즘 (축 정렬 + 1D 오버랩 병합):

      1. 방향별 분리: H, V, D 세 그룹으로 분리
         - D(대각선)는 병합 불가 -> 그대로 통과

      2. 축 정렬 (Axis Alignment):
         - 같은 그룹의 선분들을 공통 축 좌표로 정렬
         - H 선분: y1=y2=그룹 평균 y로 스냅 -> 완벽한 수평선
         - V 선분: x1=x2=그룹 평균 x로 스냅 -> 완벽한 수직선
         - 이로써 약간 어긋난 같은 벽 선분들이 정확히 같은 축에 놓임

      3. H(수평) 병합:
         a. y좌표 그룹핑: |y - y_group| <= COLLINEAR_AXIS_TOL_MM이면 같은 그룹
         b. 그룹 내 1D 구간 병합:
            - 각 선분을 x축 구간 [min(x1,x2), max(x1,x2)]으로 표현
            - x 시작점 기준 정렬
            - 순차 스캔: 현재 구간 끝 + GAP_TOL >= 다음 구간 시작이면 병합

      4. V(수직) 병합: H와 동일하되 x/y 역할 교체

    출력: step6_collinear_merged.json
    """
    logger.info(f"  [Step 6] 공선 선분 병합 (Collinear Merge)")
    logger.info(f"    알고리즘: 축 정렬 1D 오버랩 병합 "
                f"(axis_tol={COLLINEAR_AXIS_TOL_MM}mm, gap_tol={COLLINEAR_GAP_TOL_MM}mm)")

    axis_tol = COLLINEAR_AXIS_TOL_MM
    gap_tol = COLLINEAR_GAP_TOL_MM

    # 방향별 분리
    h_segs = [s for s in segments if s["orientation"] == "H"]
    v_segs = [s for s in segments if s["orientation"] == "V"]
    d_segs = [s for s in segments if s["orientation"] == "D"]

    merge_log = []

    def group_by_axis(segs, axis_key, range_key):
        """축 좌표 기준으로 그룹핑한다.

        axis_key: 'y' (H선분) 또는 'x' (V선분) - 공통 축
        range_key: 'x' (H선분) 또는 'y' (V선분) - 범위 축
        """
        if not segs:
            return []

        # 축 좌표 추출 (두 끝점의 평균)
        def axis_val(s):
            mm = s["mm_rounded"]
            return (mm[f"{axis_key}1"] + mm[f"{axis_key}2"]) / 2

        # 축 좌표 기준 정렬
        sorted_segs = sorted(segs, key=axis_val)

        # 그룹핑 (연속적으로 axis_tol 이내면 같은 그룹)
        groups = []
        current_group = [sorted_segs[0]]
        current_axis = axis_val(sorted_segs[0])

        for seg in sorted_segs[1:]:
            av = axis_val(seg)
            if abs(av - current_axis) <= axis_tol:
                current_group.append(seg)
                # 그룹 축 좌표 갱신 (이동 평균)
                current_axis = sum(axis_val(s) for s in current_group) / len(current_group)
            else:
                groups.append(current_group)
                current_group = [seg]
                current_axis = av

        groups.append(current_group)
        return groups

    def merge_1d_intervals(group, axis_key, range_key):
        """축 정렬 + 1D 구간 병합을 수행한다.

        axis_key: 공통 축 (y for H, x for V)
        range_key: 범위 축 (x for H, y for V)

        Step 1: 그룹 내 모든 선분의 축 좌표를 그룹 평균으로 정렬
        Step 2: 범위 구간 기준 오버랩/인접 병합
        """
        if not group:
            return []

        # 공통 축 좌표 (그룹 평균) -> 모든 선분을 이 값으로 정렬
        axis_avg = round(
            sum((s["mm_rounded"][f"{axis_key}1"] + s["mm_rounded"][f"{axis_key}2"]) / 2
                for s in group) / len(group)
        )

        # 범위 구간 추출
        intervals = []
        for s in group:
            mm = s["mm_rounded"]
            lo = min(mm[f"{range_key}1"], mm[f"{range_key}2"])
            hi = max(mm[f"{range_key}1"], mm[f"{range_key}2"])
            intervals.append((lo, hi, s["id"]))

        # 범위 시작점 기준 정렬
        intervals.sort(key=lambda x: x[0])

        # 순차 병합
        merged_intervals = []
        cur_lo, cur_hi, cur_ids = intervals[0][0], intervals[0][1], [intervals[0][2]]

        for lo, hi, sid in intervals[1:]:
            if lo <= cur_hi + gap_tol:
                # 겹치거나 인접 -> 병합
                cur_hi = max(cur_hi, hi)
                cur_ids.append(sid)
            else:
                # 분리 -> 현재 구간 확정
                merged_intervals.append((cur_lo, cur_hi, cur_ids))
                cur_lo, cur_hi, cur_ids = lo, hi, [sid]

        merged_intervals.append((cur_lo, cur_hi, cur_ids))

        # 병합된 선분 생성
        result = []
        ori = "H" if range_key == "x" else "V"

        for lo, hi, ids in merged_intervals:
            length = round(abs(hi - lo), 1)
            if length < 1:
                continue  # 길이 0인 선분 제거

            if ori == "H":
                mm_out = {"x1": lo, "y1": axis_avg, "x2": hi, "y2": axis_avg}
            else:
                mm_out = {"x1": axis_avg, "y1": lo, "x2": axis_avg, "y2": hi}

            merged_id = ids[0] if len(ids) == 1 else f"merged_{ids[0]}"

            result.append({
                "id": merged_id,
                "mm_rounded": mm_out,
                "length_mm": length,
                "orientation": ori,
            })

            if len(ids) > 1:
                merge_log.append({
                    "merged_id": merged_id,
                    "source_ids": ids,
                    "source_count": len(ids),
                    "axis_value": axis_avg,
                    "range": [lo, hi],
                    "orientation": ori,
                })

        return result

    # H 선분 병합
    h_groups = group_by_axis(h_segs, "y", "x")
    h_merged = []
    for group in h_groups:
        h_merged.extend(merge_1d_intervals(group, "y", "x"))

    # V 선분 병합
    v_groups = group_by_axis(v_segs, "x", "y")
    v_merged = []
    for group in v_groups:
        v_merged.extend(merge_1d_intervals(group, "x", "y"))

    # D 선분은 그대로 통과
    d_pass = []
    for seg in d_segs:
        d_pass.append({
            "id": seg["id"],
            "mm_rounded": seg["mm_rounded"],
            "length_mm": seg["length_mm"],
            "orientation": seg["orientation"],
        })

    # 결합
    all_merged = h_merged + v_merged + d_pass
    all_merged.sort(key=lambda s: s["id"])

    step6_output = {
        "step": 6,
        "name": "공선 선분 병합 (Collinear Merge)",
        "algorithm": {
            "method": "Axis-aligned 1D overlap merge",
            "axis_tolerance_mm": COLLINEAR_AXIS_TOL_MM,
            "gap_tolerance_mm": COLLINEAR_GAP_TOL_MM,
            "steps": [
                "1. H/V/D 방향별 분리 (D는 병합 불가, 통과)",
                f"2. H 축 그룹핑: |y_diff| <= {axis_tol}mm -> 같은 그룹",
                f"3. H 1D 구간 병합: gap <= {gap_tol}mm -> 병합",
                f"4. V 축 그룹핑: |x_diff| <= {axis_tol}mm -> 같은 그룹",
                f"5. V 1D 구간 병합: gap <= {gap_tol}mm -> 병합",
            ],
        },
        "input_count": len(segments),
        "output_count": len(all_merged),
        "input_breakdown": {
            "H": len(h_segs), "V": len(v_segs), "D": len(d_segs),
        },
        "output_breakdown": {
            "H": len(h_merged), "V": len(v_merged), "D": len(d_pass),
        },
        "merge_events": len(merge_log),
        "segments_absorbed": len(segments) - len(all_merged),
        "merge_details": merge_log,
        "segments": all_merged,
    }
    save_json(step6_output, out_dir / "step6_collinear_merged.json")

    logger.info(f"    입력: {len(segments)}개 -> 출력: {len(all_merged)}개")
    logger.info(f"    H: {len(h_segs)}->{len(h_merged)}, "
                f"V: {len(v_segs)}->{len(v_merged)}, "
                f"D: {len(d_segs)}->{len(d_pass)}")
    logger.info(f"    병합 이벤트: {len(merge_log)}건, "
                f"흡수된 선분: {len(segments) - len(all_merged)}개")
    logger.info(f"    -> step6_collinear_merged.json 저장")

    return all_merged


# =============================================================================
# Step 7: 구조 그리드 스냅 (Grid Snap) - NEW
# =============================================================================

def step7_grid_snap(segments, calib, out_dir):
    """선분 끝점을 구조 그리드 라인에 스냅한다.

    알고리즘:
      1. 그리드 라인 로드: calibration.json의 grid_x_mm, grid_y_mm 배열
         - grid_x_mm: 구조 기둥의 X좌표 목록 (예: [0, 6000, 8400, 14100, 18300])
         - grid_y_mm: 구조 기둥의 Y좌표 목록 (예: [0, 2000, 5600, 10400, 11900])

      2. 각 끝점의 x, y 좌표에 대해 독립적으로:
         - 가장 가까운 그리드 라인과의 거리 계산
         - 거리 <= GRID_SNAP_TOL_MM이면 그리드 값으로 스냅
         - 거리 > GRID_SNAP_TOL_MM이면 원래 값 유지

      3. 스냅 후 방향 및 길이 재계산

    그리드 스냅 근거:
      - 건축 도면의 벽은 구조 그리드(기둥 라인)에 정렬됨
      - 캘리브레이션 오차와 래스터 해상도 한계로 수 mm~수십 mm 오차 발생
      - 그리드 스냅으로 이 오차를 보정하여 정확한 구조 좌표 획득

    출력: step7_grid_snapped.json
    """
    logger.info(f"  [Step 7] 구조 그리드 스냅 (Grid Snap)")
    logger.info(f"    알고리즘: 그리드 라인 근접 좌표 정렬 (tol={GRID_SNAP_TOL_MM}mm)")

    grid_x = sorted(calib.get("grid_x_mm", []))
    grid_y = sorted(calib.get("grid_y_mm", []))

    if not grid_x and not grid_y:
        logger.info(f"    그리드 데이터 없음 - 스냅 건너뜀 (통과)")
        # 그리드 없으면 그대로 통과
        step7_output = {
            "step": 7,
            "name": "구조 그리드 스냅 (Grid Snap)",
            "algorithm": {"method": "Skipped - no grid data"},
            "input_count": len(segments),
            "output_count": len(segments),
            "snapped_endpoints": 0,
            "segments": segments,
        }
        save_json(step7_output, out_dir / "step7_grid_snapped.json")
        return segments

    snap_tol = GRID_SNAP_TOL_MM

    def snap_to_grid(value, grid_lines):
        """값을 가장 가까운 그리드 라인에 스냅한다."""
        if not grid_lines:
            return value, 0, False
        closest = min(grid_lines, key=lambda g: abs(value - g))
        dist = abs(value - closest)
        if dist <= snap_tol:
            return closest, dist, True
        return value, dist, False

    snapped_segments = []
    snap_events = []
    total_snapped_endpoints = 0

    for seg in segments:
        mm = seg["mm_rounded"]

        # 각 좌표를 독립적으로 스냅
        new_x1, dist_x1, snapped_x1 = snap_to_grid(mm["x1"], grid_x)
        new_y1, dist_y1, snapped_y1 = snap_to_grid(mm["y1"], grid_y)
        new_x2, dist_x2, snapped_x2 = snap_to_grid(mm["x2"], grid_x)
        new_y2, dist_y2, snapped_y2 = snap_to_grid(mm["y2"], grid_y)

        any_snapped = snapped_x1 or snapped_y1 or snapped_x2 or snapped_y2
        if any_snapped:
            endpoints_snapped = sum([snapped_x1, snapped_y1, snapped_x2, snapped_y2])
            total_snapped_endpoints += endpoints_snapped
            snap_events.append({
                "id": seg["id"],
                "before": mm,
                "after": {"x1": new_x1, "y1": new_y1, "x2": new_x2, "y2": new_y2},
                "snapped_coords": {
                    "x1": {"snapped": snapped_x1, "distance": round(dist_x1, 1)} if snapped_x1 else None,
                    "y1": {"snapped": snapped_y1, "distance": round(dist_y1, 1)} if snapped_y1 else None,
                    "x2": {"snapped": snapped_x2, "distance": round(dist_x2, 1)} if snapped_x2 else None,
                    "y2": {"snapped": snapped_y2, "distance": round(dist_y2, 1)} if snapped_y2 else None,
                },
            })

        new_mm = {"x1": new_x1, "y1": new_y1, "x2": new_x2, "y2": new_y2}
        length = round(math.sqrt((new_x2 - new_x1)**2 + (new_y2 - new_y1)**2), 1)

        # 방향 재분류
        new_ori = classify_orientation(new_x1, new_y1, new_x2, new_y2)

        snapped_segments.append({
            "id": seg["id"],
            "mm_rounded": new_mm,
            "length_mm": length,
            "orientation": new_ori,
        })

    # 스냅으로 길이 0이 된 선분 제거
    zero_removed = [s for s in snapped_segments if s["length_mm"] < 1]
    snapped_segments = [s for s in snapped_segments if s["length_mm"] >= 1]

    step7_output = {
        "step": 7,
        "name": "구조 그리드 스냅 (Grid Snap)",
        "algorithm": {
            "method": "Nearest grid line snap",
            "tolerance_mm": GRID_SNAP_TOL_MM,
            "grid_x_mm": grid_x,
            "grid_y_mm": grid_y,
            "grid_x_count": len(grid_x),
            "grid_y_count": len(grid_y),
            "steps": [
                "1. 각 끝점의 x, y 좌표 독립적으로 처리",
                f"2. 가장 가까운 그리드 라인 거리 계산",
                f"3. 거리 <= {snap_tol}mm이면 그리드 값으로 스냅",
                "4. 스냅 후 방향/길이 재계산",
                "5. 길이 < 1mm인 선분 제거",
            ],
        },
        "input_count": len(segments),
        "output_count": len(snapped_segments),
        "segments_with_snap": len(snap_events),
        "total_snapped_endpoints": total_snapped_endpoints,
        "zero_length_removed": len(zero_removed),
        "snap_details": snap_events[:50],  # 처음 50개만 기록
        "snap_details_truncated": len(snap_events) > 50,
        "segments": snapped_segments,
    }
    save_json(step7_output, out_dir / "step7_grid_snapped.json")

    logger.info(f"    그리드: X={grid_x}, Y={grid_y}")
    logger.info(f"    입력: {len(segments)}개 -> 출력: {len(snapped_segments)}개")
    logger.info(f"    스냅된 선분: {len(snap_events)}개, "
                f"스냅된 좌표: {total_snapped_endpoints}개")
    if zero_removed:
        logger.info(f"    길이 0 제거: {len(zero_removed)}개")
    logger.info(f"    -> step7_grid_snapped.json 저장")

    return snapped_segments


# =============================================================================
# Step 7.5: 벽체 연결 (Wall Connection) - NEW
# =============================================================================

def step7_5_wall_connection(segments, out_dir):
    """벽체 끝점을 연결하여 Revit 호환성을 높인다.

    알고리즘 (4단계):

      Stage A - H/V 정밀 직선화 (5도 Straightening):
        - 모든 선분에 대해 실제 각도를 계산
        - 수평에서 5도 이내: y1 = y2 = avg(y1, y2), orientation = "H"
        - 수직에서 5도 이내: x1 = x2 = avg(x1, x2), orientation = "V"
        - 기존 Step 5는 "D" 선분만 처리. Stage A는 H/V 포함 전체 적용

      Stage B - T-junction 연결:
        - H 선분 끝점 근처에 V 선분이 있으면 V를 연장하여 연결
        - V 선분 끝점 근처에 H 선분이 있으면 H를 연장하여 연결
        - 허용 오차: ENDPOINT_CONNECT_TOL_MM

      Stage C - L-junction 연결:
        - H/V 선분 끝점 쌍이 가까우면 코너점에서 만나도록 조정
        - 허용 오차: ENDPOINT_CONNECT_TOL_MM

      Stage D - 공선 갭 연결 (Collinear Gap Closing):
        - 같은 축 위의 H-H 또는 V-V 선분 쌍의 갭을 닫음
        - 축 허용 오차: T_JUNCTION_PERP_TOL_MM
        - 갭 허용 오차: ENDPOINT_CONNECT_TOL_MM

    출력: step7_5_wall_connection.json
    """
    logger.info(f"  [Step 7.5] 벽체 연결 (Wall Connection)")
    logger.info(f"    알고리즘: (A) 5도 직선화 + (B) T-junction + "
                f"(C) L-junction + (D) 공선 갭 연결")

    straighten_tol = HV_STRAIGHTEN_ANGLE_DEG
    connect_tol = ENDPOINT_CONNECT_TOL_MM
    perp_tol = T_JUNCTION_PERP_TOL_MM

    # 작업 복사본
    segs = [s.copy() for s in segments]
    for s in segs:
        s["mm_rounded"] = s["mm_rounded"].copy()

    # =========================================================================
    # Stage A: H/V 정밀 직선화 (5도)
    # =========================================================================
    stage_a_details = []

    for seg in segs:
        mm = seg["mm_rounded"]
        dx = abs(mm["x2"] - mm["x1"])
        dy = abs(mm["y2"] - mm["y1"])

        if dx == 0 and dy == 0:
            continue

        angle = math.degrees(math.atan2(dy, dx))  # 0~90도

        if angle <= straighten_tol:
            # 거의 수평 -> 완전 수평으로 스냅
            if mm["y1"] != mm["y2"]:
                avg_y = round((mm["y1"] + mm["y2"]) / 2)
                stage_a_details.append({
                    "id": seg["id"],
                    "original_angle": round(angle, 2),
                    "snap_direction": "H",
                    "y_before": [mm["y1"], mm["y2"]],
                    "y_after": avg_y,
                })
                mm["y1"] = avg_y
                mm["y2"] = avg_y
            seg["orientation"] = "H"
            seg["length_mm"] = round(abs(mm["x2"] - mm["x1"]), 1)

        elif angle >= (90 - straighten_tol):
            # 거의 수직 -> 완전 수직으로 스냅
            if mm["x1"] != mm["x2"]:
                avg_x = round((mm["x1"] + mm["x2"]) / 2)
                stage_a_details.append({
                    "id": seg["id"],
                    "original_angle": round(angle, 2),
                    "snap_direction": "V",
                    "x_before": [mm["x1"], mm["x2"]],
                    "x_after": avg_x,
                })
                mm["x1"] = avg_x
                mm["x2"] = avg_x
            seg["orientation"] = "V"
            seg["length_mm"] = round(abs(mm["y2"] - mm["y1"]), 1)

    logger.info(f"    Stage A (5도 직선화): {len(stage_a_details)}개 보정")

    # =========================================================================
    # Stage B: T-junction 연결
    # =========================================================================
    h_segs = [s for s in segs if s["orientation"] == "H"]
    v_segs = [s for s in segs if s["orientation"] == "V"]

    stage_b_details = []

    # B-1: H 선분 끝점 근처의 V 선분 연장
    for h in h_segs:
        hm = h["mm_rounded"]
        h_y = hm["y1"]  # H 선분은 y1 == y2 (Stage A 이후)
        h_x_min = min(hm["x1"], hm["x2"])
        h_x_max = max(hm["x1"], hm["x2"])

        for v in v_segs:
            vm = v["mm_rounded"]
            v_x = vm["x1"]  # V 선분은 x1 == x2 (Stage A 이후)
            v_y_min = min(vm["y1"], vm["y2"])
            v_y_max = max(vm["y1"], vm["y2"])

            # V의 x가 H의 x범위 안에 있는지 (약간의 여유)
            if not (h_x_min - perp_tol <= v_x <= h_x_max + perp_tol):
                continue

            # V의 끝점 중 H의 y에 가까운 것을 찾기
            dy1 = abs(vm["y1"] - h_y)
            dy2 = abs(vm["y2"] - h_y)

            # V의 y1이 H에 가깝고 연결 허용 오차 이내
            if dy1 <= connect_tol and dy1 > 0:
                # V의 y1이 H의 외부에 있고 연장하면 만나는 경우
                if (vm["y1"] < v_y_max):  # y1이 끝점
                    stage_b_details.append({
                        "type": "V_extend_to_H",
                        "v_id": v["id"], "h_id": h["id"],
                        "v_endpoint": "y1",
                        "before": vm["y1"], "after": h_y,
                        "distance": round(dy1, 1),
                    })
                    vm["y1"] = h_y
                    v["length_mm"] = round(abs(vm["y2"] - vm["y1"]), 1)

            # V의 y2가 H에 가깝고 연결 허용 오차 이내
            if dy2 <= connect_tol and dy2 > 0:
                if (vm["y2"] > v_y_min):  # y2가 끝점
                    stage_b_details.append({
                        "type": "V_extend_to_H",
                        "v_id": v["id"], "h_id": h["id"],
                        "v_endpoint": "y2",
                        "before": vm["y2"], "after": h_y,
                        "distance": round(dy2, 1),
                    })
                    vm["y2"] = h_y
                    v["length_mm"] = round(abs(vm["y2"] - vm["y1"]), 1)

    # B-2: V 선분 끝점 근처의 H 선분 연장
    for v in v_segs:
        vm = v["mm_rounded"]
        v_x = vm["x1"]  # V 선분은 x1 == x2
        v_y_min = min(vm["y1"], vm["y2"])
        v_y_max = max(vm["y1"], vm["y2"])

        for h in h_segs:
            hm = h["mm_rounded"]
            h_y = hm["y1"]  # H 선분은 y1 == y2
            h_x_min = min(hm["x1"], hm["x2"])
            h_x_max = max(hm["x1"], hm["x2"])

            # H의 y가 V의 y범위 안에 있는지
            if not (v_y_min - perp_tol <= h_y <= v_y_max + perp_tol):
                continue

            # H의 끝점 중 V의 x에 가까운 것을 찾기
            dx1 = abs(hm["x1"] - v_x)
            dx2 = abs(hm["x2"] - v_x)

            if dx1 <= connect_tol and dx1 > 0:
                stage_b_details.append({
                    "type": "H_extend_to_V",
                    "h_id": h["id"], "v_id": v["id"],
                    "h_endpoint": "x1",
                    "before": hm["x1"], "after": v_x,
                    "distance": round(dx1, 1),
                })
                hm["x1"] = v_x
                h["length_mm"] = round(abs(hm["x2"] - hm["x1"]), 1)

            if dx2 <= connect_tol and dx2 > 0:
                stage_b_details.append({
                    "type": "H_extend_to_V",
                    "h_id": h["id"], "v_id": v["id"],
                    "h_endpoint": "x2",
                    "before": hm["x2"], "after": v_x,
                    "distance": round(dx2, 1),
                })
                hm["x2"] = v_x
                h["length_mm"] = round(abs(hm["x2"] - hm["x1"]), 1)

    logger.info(f"    Stage B (T-junction): {len(stage_b_details)}개 연결")

    # =========================================================================
    # Stage C: L-junction 연결
    # =========================================================================
    stage_c_details = []

    # H/V 끝점 쌍이 가까우면 코너에서 만나도록 조정
    # Stage B에서 이미 연결된 것은 제외하기 위해 거리 > 0 체크
    for h in h_segs:
        hm = h["mm_rounded"]
        h_y = hm["y1"]
        h_endpoints_x = [("x1", hm["x1"]), ("x2", hm["x2"])]

        for v in v_segs:
            vm = v["mm_rounded"]
            v_x = vm["x1"]
            v_endpoints_y = [("y1", vm["y1"]), ("y2", vm["y2"])]

            for h_ep_name, h_ep_x in h_endpoints_x:
                for v_ep_name, v_ep_y in v_endpoints_y:
                    dist = math.sqrt((h_ep_x - v_x)**2 + (h_y - v_ep_y)**2)

                    if 0 < dist <= connect_tol:
                        # 코너 포인트: V의 x + H의 y
                        corner_x = v_x
                        corner_y = h_y

                        # H의 끝점을 코너로
                        if hm[h_ep_name] != corner_x:
                            stage_c_details.append({
                                "type": "L_junction",
                                "h_id": h["id"], "v_id": v["id"],
                                "corner": {"x": corner_x, "y": corner_y},
                                "h_endpoint": h_ep_name,
                                "h_x_before": hm[h_ep_name],
                                "h_x_after": corner_x,
                                "v_endpoint": v_ep_name,
                                "v_y_before": vm[v_ep_name],
                                "v_y_after": corner_y,
                                "distance": round(dist, 1),
                            })
                            hm[h_ep_name] = corner_x
                            h["length_mm"] = round(abs(hm["x2"] - hm["x1"]), 1)

                        # V의 끝점을 코너로
                        if vm[v_ep_name] != corner_y:
                            vm[v_ep_name] = corner_y
                            v["length_mm"] = round(abs(vm["y2"] - vm["y1"]), 1)

    logger.info(f"    Stage C (L-junction): {len(stage_c_details)}개 연결")

    # =========================================================================
    # Stage D: 공선 갭 연결 (Collinear Gap Closing)
    # =========================================================================
    stage_d_details = []

    def close_collinear_gaps(seg_list, axis):
        """같은 축 위의 선분 쌍의 갭을 닫는다.

        axis: 'H' (y축이 같음, x로 정렬) 또는 'V' (x축이 같음, y로 정렬)
        """
        if len(seg_list) < 2:
            return

        # 축 좌표로 그룹화
        groups = {}
        for s in seg_list:
            mm = s["mm_rounded"]
            if axis == "H":
                key = mm["y1"]  # H 선분은 y1 == y2
            else:
                key = mm["x1"]  # V 선분은 x1 == x2
            groups.setdefault(key, []).append(s)

        # 같은 축 값뿐 아니라, 근접한 축 값도 같은 그룹으로 (perp_tol 이내)
        merged_groups = {}
        sorted_keys = sorted(groups.keys())
        for k in sorted_keys:
            merged = False
            for mk in merged_groups:
                if abs(k - mk) <= perp_tol:
                    merged_groups[mk].extend(groups[k])
                    merged = True
                    break
            if not merged:
                merged_groups[k] = list(groups[k])

        for group_key, group_segs in merged_groups.items():
            if len(group_segs) < 2:
                continue

            # 선분을 주축 방향으로 정렬
            if axis == "H":
                group_segs.sort(key=lambda s: min(s["mm_rounded"]["x1"],
                                                   s["mm_rounded"]["x2"]))
            else:
                group_segs.sort(key=lambda s: min(s["mm_rounded"]["y1"],
                                                   s["mm_rounded"]["y2"]))

            for i in range(len(group_segs) - 1):
                s1 = group_segs[i]
                s2 = group_segs[i + 1]
                m1 = s1["mm_rounded"]
                m2 = s2["mm_rounded"]

                if axis == "H":
                    end1 = max(m1["x1"], m1["x2"])
                    start2 = min(m2["x1"], m2["x2"])
                    gap = start2 - end1
                else:
                    end1 = max(m1["y1"], m1["y2"])
                    start2 = min(m2["y1"], m2["y2"])
                    gap = start2 - end1

                if 0 < gap <= connect_tol:
                    # 갭 중간점으로 양쪽 끝점 이동
                    mid = round((end1 + start2) / 2)

                    if axis == "H":
                        # s1의 오른쪽 끝점 연장
                        if m1["x2"] >= m1["x1"]:
                            m1["x2"] = mid
                        else:
                            m1["x1"] = mid
                        # s2의 왼쪽 끝점 연장
                        if m2["x1"] <= m2["x2"]:
                            m2["x1"] = mid
                        else:
                            m2["x2"] = mid
                        s1["length_mm"] = round(abs(m1["x2"] - m1["x1"]), 1)
                        s2["length_mm"] = round(abs(m2["x2"] - m2["x1"]), 1)
                    else:
                        if m1["y2"] >= m1["y1"]:
                            m1["y2"] = mid
                        else:
                            m1["y1"] = mid
                        if m2["y1"] <= m2["y2"]:
                            m2["y1"] = mid
                        else:
                            m2["y2"] = mid
                        s1["length_mm"] = round(abs(m1["y2"] - m1["y1"]), 1)
                        s2["length_mm"] = round(abs(m2["y2"] - m2["y1"]), 1)

                    stage_d_details.append({
                        "type": f"collinear_gap_{axis}",
                        "seg1_id": s1["id"], "seg2_id": s2["id"],
                        "gap_mm": round(gap, 1),
                        "midpoint": mid,
                        "axis_value": group_key,
                    })

    close_collinear_gaps(h_segs, "H")
    close_collinear_gaps(v_segs, "V")

    logger.info(f"    Stage D (공선 갭): {len(stage_d_details)}개 연결")

    # =========================================================================
    # 결과 조립
    # =========================================================================
    # D 선분(대각선)은 Stage A에서 직선화 안 된 것들 - 그대로 유지
    d_segs = [s for s in segs if s["orientation"] == "D"]
    result = h_segs + v_segs + d_segs

    # 길이 0 선분 제거
    zero_removed = [s for s in result if s["length_mm"] < 1]
    result = [s for s in result if s["length_mm"] >= 1]

    # 방향별 통계
    ori_counts = {"H": 0, "V": 0, "D": 0}
    for s in result:
        ori_counts[s["orientation"]] = ori_counts.get(s["orientation"], 0) + 1

    total_connections = (len(stage_b_details) + len(stage_c_details)
                        + len(stage_d_details))

    step7_5_output = {
        "step": "7.5",
        "name": "벽체 연결 (Wall Connection)",
        "algorithm": {
            "method": "4-stage: H/V Straightening + T-junction + L-junction + Collinear Gap",
            "stage_A": {
                "name": "H/V 정밀 직선화",
                "angle_threshold_deg": HV_STRAIGHTEN_ANGLE_DEG,
            },
            "stage_B": {
                "name": "T-junction 연결",
                "connect_tolerance_mm": ENDPOINT_CONNECT_TOL_MM,
                "perp_tolerance_mm": T_JUNCTION_PERP_TOL_MM,
            },
            "stage_C": {
                "name": "L-junction 연결",
                "connect_tolerance_mm": ENDPOINT_CONNECT_TOL_MM,
            },
            "stage_D": {
                "name": "공선 갭 연결",
                "connect_tolerance_mm": ENDPOINT_CONNECT_TOL_MM,
                "perp_tolerance_mm": T_JUNCTION_PERP_TOL_MM,
            },
        },
        "input_count": len(segments),
        "output_count": len(result),
        "stage_A_straightened": len(stage_a_details),
        "stage_B_t_junctions": len(stage_b_details),
        "stage_C_l_junctions": len(stage_c_details),
        "stage_D_gaps_closed": len(stage_d_details),
        "total_connections": total_connections,
        "zero_length_removed": len(zero_removed),
        "stage_A_details": stage_a_details[:50],  # 상위 50개만 (파일 크기 제한)
        "stage_B_details": stage_b_details,
        "stage_C_details": stage_c_details,
        "stage_D_details": stage_d_details,
        "output_orientation": ori_counts,
        "segments": result,
    }
    save_json(step7_5_output, out_dir / "step7_5_wall_connection.json")

    logger.info(f"    입력: {len(segments)}개 -> 출력: {len(result)}개")
    logger.info(f"    Stage A (5도 직선화): {len(stage_a_details)}개 보정")
    logger.info(f"    Stage B (T-junction): {len(stage_b_details)}개 연결")
    logger.info(f"    Stage C (L-junction): {len(stage_c_details)}개 연결")
    logger.info(f"    Stage D (공선 갭): {len(stage_d_details)}개 연결")
    logger.info(f"    총 연결: {total_connections}개")
    if zero_removed:
        logger.info(f"    길이 0 제거: {len(zero_removed)}개")
    logger.info(f"    방향 분포: H={ori_counts.get('H',0)}, "
                f"V={ori_counts.get('V',0)}, D={ori_counts.get('D',0)}")
    logger.info(f"    -> step7_5_wall_connection.json 저장")

    return result


# =============================================================================
# Step 8: 좌표 범위 검증 + 이상치 탐지 (이전 Step 4)
# =============================================================================

def step8_validate(segments, calib, out_dir):
    """mm 좌표를 구조 치수와 비교하여 검증한다.

    알고리즘:
      - 최소 벽체 길이 필터: MIN_WALL_LENGTH_MM 미만 선분 제거
      - 전체 좌표 범위(bounding box) 계산
      - 구조 치수(structural_dimensions)와 비교
      - 이상치 탐지: 구조 범위 + 마진(500mm) 밖의 선분 플래그
      - in_bounds / out_of_bounds 분류

    출력: step8_validated.json (검증 결과 + 이상치 목록)
    """
    logger.info("  [Step 8] 좌표 범위 검증 + 이상치 탐지")
    logger.info(f"    알고리즘: 최소길이 필터({MIN_WALL_LENGTH_MM}mm) + "
                f"구조 치수 비교 + 마진 {OUTLIER_MARGIN_MM}mm 이상치 탐지")

    # 최소 벽체 길이 필터 - 짧은 노이즈 선분 제거
    short_removed = [s for s in segments if s["length_mm"] < MIN_WALL_LENGTH_MM]
    segments = [s for s in segments if s["length_mm"] >= MIN_WALL_LENGTH_MM]
    if short_removed:
        logger.info(f"    짧은 선분 제거: {len(short_removed)}개 (< {MIN_WALL_LENGTH_MM}mm)")

    dims = calib.get("structural_dimensions", {})
    struct_w = dims.get("width_mm", None)
    struct_h = dims.get("height_mm", None)

    all_x = []
    all_y = []
    for seg in segments:
        mm = seg["mm_rounded"]
        all_x.extend([mm["x1"], mm["x2"]])
        all_y.extend([mm["y1"], mm["y2"]])

    if all_x:
        bbox = {
            "x_min": min(all_x), "x_max": max(all_x),
            "y_min": min(all_y), "y_max": max(all_y),
            "width_mm": max(all_x) - min(all_x),
            "height_mm": max(all_y) - min(all_y),
        }
    else:
        bbox = {"x_min": 0, "x_max": 0, "y_min": 0, "y_max": 0,
                "width_mm": 0, "height_mm": 0}

    # 구조 치수 대비 비교
    dimension_comparison = {}
    if struct_w and struct_h:
        dimension_comparison = {
            "structural_width_mm": struct_w,
            "structural_height_mm": struct_h,
            "detected_width_mm": bbox["width_mm"],
            "detected_height_mm": bbox["height_mm"],
            "width_coverage_percent": round(bbox["width_mm"] / struct_w * 100, 1),
            "height_coverage_percent": round(bbox["height_mm"] / struct_h * 100, 1),
        }

    # 이상치 탐지 (구조 범위 + 마진 밖)
    margin = OUTLIER_MARGIN_MM
    if struct_w and struct_h:
        x_lo, x_hi = -margin, struct_w + margin
        y_lo, y_hi = -margin, struct_h + margin
    else:
        # 구조 치수 없으면 전체 범위의 110%를 사용
        x_range = bbox["x_max"] - bbox["x_min"]
        y_range = bbox["y_max"] - bbox["y_min"]
        x_lo = bbox["x_min"] - x_range * 0.1
        x_hi = bbox["x_max"] + x_range * 0.1
        y_lo = bbox["y_min"] - y_range * 0.1
        y_hi = bbox["y_max"] + y_range * 0.1

    validated = []
    in_bounds_count = 0
    outliers = []

    for seg in segments:
        mm = seg["mm_rounded"]
        x_ok = (x_lo <= mm["x1"] <= x_hi and x_lo <= mm["x2"] <= x_hi)
        y_ok = (y_lo <= mm["y1"] <= y_hi and y_lo <= mm["y2"] <= y_hi)
        is_in = x_ok and y_ok

        entry = {
            "id": seg["id"],
            "mm_rounded": seg["mm_rounded"],
            "length_mm": seg["length_mm"],
            "orientation": seg["orientation"],
            "in_bounds": is_in,
        }
        validated.append(entry)

        if is_in:
            in_bounds_count += 1
        else:
            outliers.append({
                "id": seg["id"],
                "mm": seg["mm_rounded"],
                "reason": "outside structural bounds + margin",
            })

    step8_output = {
        "step": 8,
        "name": "좌표 범위 검증 + 이상치 탐지",
        "algorithm": {
            "method": "Min-length filter + structural dimension comparison + margin-based outlier detection",
            "min_wall_length_mm": MIN_WALL_LENGTH_MM,
            "short_segments_removed": len(short_removed),
            "bounds": {"x_lo": x_lo, "x_hi": x_hi, "y_lo": y_lo, "y_hi": y_hi},
            "margin_mm": OUTLIER_MARGIN_MM,
        },
        "bounding_box_mm": bbox,
        "dimension_comparison": dimension_comparison,
        "total_segments": len(validated),
        "in_bounds_count": in_bounds_count,
        "outlier_count": len(outliers),
        "outlier_ratio_percent": round(len(outliers) / max(len(validated), 1) * 100, 1),
        "outliers": outliers,
        "segments": validated,
    }
    save_json(step8_output, out_dir / "step8_validated.json")

    logger.info(f"    바운딩 박스: X=[{bbox['x_min']}, {bbox['x_max']}], "
                f"Y=[{bbox['y_min']}, {bbox['y_max']}] mm")
    if dimension_comparison:
        logger.info(f"    구조 대비: 폭 {dimension_comparison['width_coverage_percent']}%, "
                     f"높이 {dimension_comparison['height_coverage_percent']}%")
    logger.info(f"    정상: {in_bounds_count}개, 이상치: {len(outliers)}개 "
                f"({step8_output['outlier_ratio_percent']}%)")
    logger.info(f"    -> step8_validated.json 저장")

    return validated


# =============================================================================
# Step 9: 벽체 통계 분석 (mm 공간) (이전 Step 5)
# =============================================================================

def step9_wall_stats(validated, out_dir):
    """mm 좌표 기반 벽체 통계를 분석한다.

    알고리즘:
      - mm 길이 분포 (min, max, mean, median, 총 길이)
      - 방향별 통계 (H/V/D 각각의 개수, 비율, 평균 길이)
      - 길이 히스토그램 (mm 구간별)
      - 총 벽 길이 (m 단위)

    출력: step9_wall_stats.json
    """
    logger.info("  [Step 9] 벽체 통계 분석 (mm 공간)")
    logger.info("    알고리즘: mm 길이 분포 + 방향별 통계 + 히스토그램")

    # in_bounds인 선분만 통계
    in_bounds = [s for s in validated if s.get("in_bounds", True)]
    all_segs = validated

    lengths = [s["length_mm"] for s in in_bounds]
    total_length_mm = sum(lengths)

    # 전체 길이 통계
    if lengths:
        length_stats = {
            "count": len(lengths),
            "min_mm": round(min(lengths), 1),
            "max_mm": round(max(lengths), 1),
            "mean_mm": round(sum(lengths) / len(lengths), 1),
            "median_mm": round(percentile(lengths, 50), 1),
            "p25_mm": round(percentile(lengths, 25), 1),
            "p75_mm": round(percentile(lengths, 75), 1),
            "total_length_mm": round(total_length_mm, 1),
            "total_length_m": round(total_length_mm / 1000, 2),
        }
    else:
        length_stats = {}

    # 방향별 통계
    orientation_stats = {}
    for ori in ["H", "V", "D"]:
        ori_segs = [s for s in in_bounds if s.get("orientation") == ori]
        ori_lengths = [s["length_mm"] for s in ori_segs]
        if ori_lengths:
            orientation_stats[ori] = {
                "count": len(ori_segs),
                "ratio_percent": round(len(ori_segs) / max(len(in_bounds), 1) * 100, 1),
                "mean_length_mm": round(sum(ori_lengths) / len(ori_lengths), 1),
                "total_length_mm": round(sum(ori_lengths), 1),
                "min_length_mm": round(min(ori_lengths), 1),
                "max_length_mm": round(max(ori_lengths), 1),
            }
        else:
            orientation_stats[ori] = {"count": 0, "ratio_percent": 0}

    # 길이 히스토그램 (mm)
    length_histogram = make_histogram(
        lengths, [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 50000]
    )

    step9_output = {
        "step": 9,
        "name": "벽체 통계 분석 (mm 공간)",
        "algorithm": "mm 단위 길이 분포 + 방향별(H/V/D) 통계 + 히스토그램",
        "scope": f"in_bounds 선분만 ({len(in_bounds)}/{len(all_segs)}개)",
        "length_stats_mm": length_stats,
        "orientation_stats": {
            "H_horizontal": orientation_stats.get("H", {}),
            "V_vertical": orientation_stats.get("V", {}),
            "D_diagonal": orientation_stats.get("D", {}),
        },
        "length_histogram_mm": length_histogram,
        "summary": {
            "total_wall_count": len(in_bounds),
            "total_wall_length_m": length_stats.get("total_length_m", 0),
            "dominant_orientation": max(
                orientation_stats, key=lambda k: orientation_stats[k].get("count", 0)
            ) if orientation_stats else "N/A",
        },
    }
    save_json(step9_output, out_dir / "step9_wall_stats.json")

    logger.info(f"    총 벽 수: {len(in_bounds)}개, 총 길이: {length_stats.get('total_length_m', 0)}m")
    logger.info(f"    H: {orientation_stats.get('H', {}).get('count', 0)}개, "
                f"V: {orientation_stats.get('V', {}).get('count', 0)}개, "
                f"D: {orientation_stats.get('D', {}).get('count', 0)}개")
    logger.info(f"    길이: min={length_stats.get('min_mm',0)}mm, "
                f"max={length_stats.get('max_mm',0)}mm, "
                f"mean={length_stats.get('mean_mm',0)}mm")
    logger.info(f"    -> step9_wall_stats.json 저장")

    return step9_output


# =============================================================================
# 시각화 (Visualization)
# =============================================================================

ORI_COLORS = {"H": "#E74C3C", "V": "#2E86C1", "D": "#27AE60"}
ORI_LABELS = {"H": "Horizontal", "V": "Vertical", "D": "Diagonal"}


def _draw_walls(ax, segments, calib, title, show_grid=True):
    """단일 패널에 벽 선분을 그린다."""
    dims = calib.get("structural_dimensions", {})
    struct_w = dims.get("width_mm", 0)
    struct_h = dims.get("height_mm", 0)

    # 구조 경계 (점선)
    if struct_w and struct_h:
        rect = plt.Rectangle((0, 0), struct_w, struct_h,
                              linewidth=1.5, edgecolor='black',
                              facecolor='none', linestyle='--', zorder=1)
        ax.add_patch(rect)

    # 그리드 라인
    if show_grid:
        grid_x = calib.get("grid_x_mm", [])
        grid_y = calib.get("grid_y_mm", [])
        for gx in grid_x:
            ax.axvline(x=gx, color='#CCCCCC', linewidth=0.5, linestyle=':', zorder=0)
        for gy in grid_y:
            ax.axhline(y=gy, color='#CCCCCC', linewidth=0.5, linestyle=':', zorder=0)

    # 벽 선분 그리기
    counts = {"H": 0, "V": 0, "D": 0}
    for seg in segments:
        mm = seg.get("mm_rounded", {})
        ori = seg.get("orientation", "D")
        color = ORI_COLORS.get(ori, "#888888")
        lw = 2.0 if ori != "D" else 1.2
        ax.plot([mm["x1"], mm["x2"]], [mm["y1"], mm["y2"]],
                color=color, linewidth=lw, solid_capstyle='round', zorder=2)
        counts[ori] = counts.get(ori, 0) + 1

    # 축 설정
    margin = 500
    if struct_w and struct_h:
        ax.set_xlim(-margin, struct_w + margin)
        ax.set_ylim(-margin, struct_h + margin)
    ax.set_aspect('equal')
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_title(f"{title}\n({sum(counts.values())} segs: "
                 f"H={counts['H']}, V={counts['V']}, D={counts['D']})",
                 fontsize=10)


def visualize_pipeline(step3_segs, final_segs, calib, img_name, out_dir):
    """파이프라인 전후 비교 시각화를 생성한다.

    출력:
      - viz_comparison.png: 2패널 (최적화 전/후)
      - viz_final.png: 최종 결과 단일 이미지
    """
    if not HAS_MATPLOTLIB:
        logger.warning("    matplotlib 미설치 - 시각화 건너뜀 (pip install matplotlib)")
        return

    logger.info("  [Visualization] 파이프라인 시각화 생성")

    # --- 비교 이미지 (2패널) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    fig.suptitle(f"{img_name}", fontsize=14, fontweight='bold')

    _draw_walls(ax1, step3_segs, calib,
                "Step 3: Before Optimization (Rounded mm)", show_grid=True)
    _draw_walls(ax2, final_segs, calib,
                "Step 8: After Optimization (Final)", show_grid=True)

    # 범례
    legend_patches = [mpatches.Patch(color=c, label=ORI_LABELS[k])
                      for k, c in ORI_COLORS.items()]
    legend_patches.append(mpatches.Patch(edgecolor='black', facecolor='none',
                                          linestyle='--', label='Structural Boundary'))
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, fontsize=10)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    comp_path = out_dir / "viz_comparison.png"
    fig.savefig(comp_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"    -> viz_comparison.png 저장")

    # --- 최종 결과 단일 이미지 ---
    fig2, ax = plt.subplots(1, 1, figsize=(14, 10))
    _draw_walls(ax, final_segs, calib,
                f"{img_name} - Final Walls", show_grid=True)

    legend_patches2 = [mpatches.Patch(color=c, label=ORI_LABELS[k])
                       for k, c in ORI_COLORS.items()]
    fig2.legend(handles=legend_patches2, loc='lower center', ncol=3, fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    final_path = out_dir / "viz_final.png"
    fig2.savefig(final_path, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    logger.info(f"    -> viz_final.png 저장")


# =============================================================================
# Step 10: MagnoLevelData v3.0 내보내기 - NEW
# =============================================================================

def step10_export_magno(validated, params, img_name, out_dir):
    """MagnoLevelData v3.0 스키마로 최종 JSON을 내보낸다.

    알고리즘:
      - in_bounds 벽체만 추출
      - 벽 좌표를 Point3D 형식으로 매핑:
        startPoint = {x: mm_x1, y: mm_y1, z: 0.0}
        endPoint   = {x: mm_x2, y: mm_y2, z: 0.0}
      - z = 0.0 (해당 Level 바닥에서의 상대 높이)
      - doors, floors, verticalConnections는 빈 배열 (벽체만 추출 단계)

    출력: magno_level_data.json (MagnoLevelData v3.0)
    """
    logger.info("  [Step 10] MagnoLevelData v3.0 내보내기")

    in_bounds = [s for s in validated if s.get("in_bounds", True)]

    walls = []
    for i, seg in enumerate(in_bounds, 1):
        mm = seg["mm_rounded"]
        walls.append({
            "id": f"w_{i}",
            "geometry": {
                "startPoint": {"x": mm["x1"], "y": mm["y1"], "z": 0.0},
                "endPoint": {"x": mm["x2"], "y": mm["y2"], "z": 0.0},
            },
        })

    magno_data = {
        "metaData": {
            "fileType": "Magno_Level_Data",
            "version": "3.0",
        },
        "levelSettings": {
            "levelName": params["level"],
            "levelHeight": params["wall_height"],
            "wallThickness": params["wall_thickness"],
        },
        "elements": {
            "walls": walls,
            "doors": [],
            "floors": [],
            "verticalConnections": [],
        },
    }

    out_path = out_dir / "magno_level_data.json"
    save_json(magno_data, out_path)

    logger.info(f"    벽체: {len(walls)}개 (in_bounds only)")
    logger.info(f"    레벨: {params['level']}, 높이: {params['wall_height']}mm, "
                f"두께: {params['wall_thickness']}mm")
    logger.info(f"    -> magno_level_data.json 저장")

    return magno_data


# =============================================================================
# 소스 run 탐색
# =============================================================================

def resolve_source_run(source_run_setting):
    """line_vectorize 소스 run 폴더를 해석한다."""
    if source_run_setting == "latest":
        if not LINE_VEC_RUNS_DIR.exists():
            logger.error(f"line_vectorize/runs 디렉토리가 없습니다: {LINE_VEC_RUNS_DIR}")
            sys.exit(1)
        runs = sorted([d for d in LINE_VEC_RUNS_DIR.iterdir()
                        if d.is_dir() and d.name.startswith("run_")])
        if not runs:
            logger.error(f"line_vectorize/runs에 run 폴더가 없습니다")
            sys.exit(1)
        return runs[-1]
    else:
        path = LINE_VEC_RUNS_DIR / source_run_setting
        if not path.exists():
            logger.error(f"소스 run 폴더가 없습니다: {path}")
            sys.exit(1)
        return path


def find_line_segments(source_run_dir, image_filter=None):
    """소스 run 디렉토리에서 line_segments.json을 찾는다."""
    results = []
    for subdir in sorted(source_run_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if image_filter and subdir.name != image_filter:
            continue
        json_path = subdir / "line_segments.json"
        if json_path.exists():
            results.append((subdir.name, json_path))
    return results


# =============================================================================
# Run 관리
# =============================================================================

def get_next_run_number(runs_dir):
    """runs 디렉토리에서 다음 run 번호를 반환한다."""
    if not runs_dir.exists():
        return 1
    existing = [d.name for d in runs_dir.iterdir()
                if d.is_dir() and d.name.startswith("run_")]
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


def build_param_summary(params):
    """매개변수를 폴더 이름용 약어 문자열로 변환한다."""
    return (
        f"L{params['level']}"
        f"_H{params['wall_height']}"
        f"_T{params['wall_thickness']}"
        f"_R{params['round_to']}"
    )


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


def save_config(run_dir, run_id, folder_name, tag, params, calib_path,
                source_run, results, total_time):
    """config.json을 저장한다."""
    config = {
        "run_id": run_id,
        "run_folder": folder_name,
        "tag": tag,
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "pipeline_version": "GB1",
        "pipeline_stages": "10 steps (Step 0-9)",
        "stage_descriptions": {
            "step0": "Calibration 로드 + 검증",
            "step1": "원본 선분 통계 분석 (px)",
            "step2": "픽셀 -> mm 좌표 변환 (Raw float)",
            "step3": "mm 좌표 반올림/정규화",
            "step4": "중복 선분 제거 (Deduplication)",
            "step5": "대각선 아티팩트 필터",
            "step6": "공선 선분 병합 (Collinear Merge)",
            "step7": "구조 그리드 스냅 (Grid Snap)",
            "step8": "좌표 범위 검증 + 이상치 탐지",
            "step9": "벽체 통계 분석 (mm)",
        },
        "optimization_params": {
            "dedup_tolerance_mm": DEDUP_TOL_MM,
            "diagonal_min_length_mm": DIAG_MIN_LENGTH_MM,
            "diagonal_snap_angle_deg": DIAG_SNAP_ANGLE_DEG,
            "collinear_axis_tolerance_mm": COLLINEAR_AXIS_TOL_MM,
            "collinear_gap_tolerance_mm": COLLINEAR_GAP_TOL_MM,
            "grid_snap_tolerance_mm": GRID_SNAP_TOL_MM,
        },
        "calibration_file": str(calib_path),
        "source_run": str(source_run),
        "parameters": params,
        "results": results,
        "total_processing_time_seconds": round(total_time, 2),
        "system_info": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        }
    }
    config_path = run_dir / "config.json"
    save_json(config, config_path)
    logger.info(f"설정 저장: {config_path}")


# =============================================================================
# 이미지 단위 처리
# =============================================================================

def process_single_image(img_name, json_path, output_dir, calib, params):
    """단일 이미지에 대해 Step 0-9 전체 파이프라인을 실행한다."""
    t0 = time.time()
    img_out_dir = output_dir / img_name
    img_out_dir.mkdir(parents=True, exist_ok=True)

    # line_segments.json 로드
    with open(json_path, "r", encoding="utf-8") as f:
        segments_data = json.load(f)

    segments_list = segments_data.get("line_segments", [])
    if not segments_list:
        logger.warning(f"  {img_name}: 선분이 없습니다 - 건너뜀")
        return None

    # Step 0: Calibration 사본 저장
    is_auto = calib.get("auto_calibrated", False)
    step0_data = {
        "step": 0,
        "name": "Calibration" + (" (자동 - bbox 기반)" if is_auto else " (수동)"),
        "calibration_mode": "auto" if is_auto else "manual",
        "origin_px": {"x": calib["origin_px_x"], "y": calib["origin_px_y"]},
        "scale": {"mm_per_pixel_x": calib["mm_per_pixel_x"],
                  "mm_per_pixel_y": calib["mm_per_pixel_y"]},
        "structural_dimensions": calib.get("structural_dimensions", {}),
        "grid_x_mm": calib.get("grid_x_mm", []),
        "grid_y_mm": calib.get("grid_y_mm", []),
    }
    if is_auto:
        step0_data["auto_calibration_details"] = {
            "bbox_px": calib.get("bbox_px", {}),
            "default_scale_used": calib["mm_per_pixel_x"],
            "note": "바운딩 박스 기반 자동 캘리브레이션 + 그리드 자동 감지",
        }
    save_json(step0_data, img_out_dir / "step0_calibration.json")
    calib_mode_str = "자동(bbox)" if is_auto else "수동"
    logger.info(f"  [Step 0] Calibration 저장 ({calib_mode_str})")

    # Step 1: 원본 통계
    step1_raw_stats(segments_data, img_out_dir)

    # Step 2: px -> mm 변환 (raw)
    converted = step2_convert_to_mm(segments_list, calib, img_out_dir)

    # Step 3: mm 반올림
    rounded = step3_round_mm(converted, params["round_to"], img_out_dir)

    # Step 4: 중복 제거 (NEW)
    deduplicated = step4_deduplicate(rounded, img_out_dir)

    # Step 5: 대각선 필터 (NEW)
    diagonal_filtered = step5_diagonal_filter(deduplicated, img_out_dir)

    # Step 6: 공선 병합 (NEW)
    collinear_merged = step6_collinear_merge(diagonal_filtered, img_out_dir)

    # Step 7: 그리드 스냅 (NEW)
    grid_snapped = step7_grid_snap(collinear_merged, calib, img_out_dir)

    # Step 7.5: 벽체 연결 (NEW)
    wall_connected = step7_5_wall_connection(grid_snapped, img_out_dir)

    # Step 8: 검증 (이전 Step 4)
    validated = step8_validate(wall_connected, calib, img_out_dir)

    # Step 9: 벽체 통계 (이전 Step 5)
    wall_stats = step9_wall_stats(validated, img_out_dir)

    # Visualization: 전후 비교 이미지 생성
    # step3 rounded를 "before", validated를 "after"로 비교
    step3_for_viz = [{"mm_rounded": s["mm_rounded"], "orientation": s["orientation"]}
                     for s in rounded]
    final_for_viz = [s for s in validated if s.get("in_bounds", True)]
    visualize_pipeline(step3_for_viz, final_for_viz, calib, img_name, img_out_dir)

    # Step 10: MagnoLevelData v3.0 내보내기
    step10_export_magno(validated, params, img_name, img_out_dir)

    elapsed_ms = round((time.time() - t0) * 1000)

    stats = {
        "total_segments": len(segments_list),
        "after_dedup": len(deduplicated),
        "after_diag_filter": len(diagonal_filtered),
        "after_collinear_merge": len(collinear_merged),
        "after_grid_snap": len(grid_snapped),
        "after_wall_connect": len(wall_connected),
        "in_bounds": wall_stats["summary"]["total_wall_count"],
        "outliers": len(wall_connected) - wall_stats["summary"]["total_wall_count"],
        "total_wall_length_m": wall_stats["summary"]["total_wall_length_m"],
        "processing_time_ms": elapsed_ms,
    }

    logger.info(f"  완료: {img_name} - {elapsed_ms}ms")
    logger.info(f"  파이프라인 요약: {len(segments_list)} -> "
                f"dedup:{len(deduplicated)} -> diag:{len(diagonal_filtered)} -> "
                f"merge:{len(collinear_merged)} -> snap:{len(grid_snapped)} -> "
                f"connect:{len(wall_connected)} -> "
                f"valid:{wall_stats['summary']['total_wall_count']}")

    return stats


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="픽셀 좌표 -> mm 변환 파이프라인 (GB1, 10단계 세분화)\n\n"
                    "캘리브레이션 모드:\n"
                    "  --calibration       : 단일 캘리브레이션 (전체 이미지에 동일 적용)\n"
                    "  --calibration-map   : 이미지별 캘리브레이션 매핑 (수동+자동 혼합)\n"
                    "  (둘 다 없으면)       : 전체 자동 캘리브레이션",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Calibration 옵션 (상호 배타적이 아님 - map이 우선)
    parser.add_argument(
        "--calibration", type=str, default=None,
        help="calibration.json 경로 (단일 모드: 전체 이미지에 동일 적용)"
    )
    parser.add_argument(
        "--calibration-map", type=str, default=None,
        help="calibration_map.json 경로 (이미지별 수동/자동 매핑)"
    )
    parser.add_argument(
        "--default-scale", type=float, default=DEFAULT_SCALE_MM_PER_PX,
        help=f"자동 캘리브레이션 기본 스케일 mm/px (기본: {DEFAULT_SCALE_MM_PER_PX})"
    )
    # 소스/출력 옵션
    parser.add_argument(
        "--source-run", type=str, default="latest",
        help="line_vectorize 소스 run (기본: latest)"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="특정 이미지만 처리 (예: digeut_plan_floor1_STR_Result)"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="run 폴더에 추가할 선택적 태그"
    )
    # 벽체 파라미터
    parser.add_argument(
        "--level", type=str, default=DEFAULT_LEVEL,
        help=f"층 이름 (기본: {DEFAULT_LEVEL})"
    )
    parser.add_argument(
        "--wall-height", type=int, default=DEFAULT_WALL_HEIGHT,
        help=f"벽 높이 mm (기본: {DEFAULT_WALL_HEIGHT})"
    )
    parser.add_argument(
        "--wall-thickness", type=int, default=DEFAULT_WALL_THICKNESS,
        help=f"벽 두께 mm (기본: {DEFAULT_WALL_THICKNESS})"
    )
    parser.add_argument(
        "--round-to", type=int, default=DEFAULT_ROUND_TO,
        help=f"mm 반올림 단위 (기본: {DEFAULT_ROUND_TO})"
    )
    return parser.parse_args()


# =============================================================================
# 메인 실행
# =============================================================================

def resolve_calibration_for_image(img_name, json_path, calib_mode,
                                  global_calib, calib_map_data, default_scale):
    """이미지별 캘리브레이션을 결정한다.

    Returns:
        (calib_dict, mode_str) 튜플
    """
    if calib_mode == "single":
        return global_calib, "수동(공통)"

    if calib_mode == "map":
        img_config = calib_map_data.get("images", {}).get(img_name, {})
        if "calibration_file" in img_config:
            calib_file = Path(img_config["calibration_file"])
            if not calib_file.is_absolute():
                calib_file = SCRIPT_DIR / "calibration" / calib_file
            calib_file = calib_file.resolve()
            if calib_file.exists():
                calib = step0_load_calibration(calib_file, SCRIPT_DIR)
                return calib, f"수동({calib_file.name})"
            else:
                logger.warning(f"    캘리브레이션 파일 없음: {calib_file} -> 자동 전환")

    # Auto-calibrate (map에서 미등록이거나, auto 모드)
    with open(json_path, "r", encoding="utf-8") as f:
        seg_data = json.load(f)
    calib = auto_calibrate(seg_data, default_scale)
    dims = calib["structural_dimensions"]
    grid_x_n = len(calib["grid_x_mm"])
    grid_y_n = len(calib["grid_y_mm"])
    logger.info(f"    자동 캘리브레이션: {dims['width_mm']:.0f} x {dims['height_mm']:.0f} mm, "
                f"scale={default_scale}mm/px")
    logger.info(f"    자동 그리드: X={grid_x_n}개{calib['grid_x_mm']}, "
                f"Y={grid_y_n}개{calib['grid_y_mm']}")
    return calib, f"자동(bbox, {default_scale}mm/px)"


if __name__ == "__main__":
    args = parse_args()

    params = {
        "level": args.level,
        "wall_height": args.wall_height,
        "wall_thickness": args.wall_thickness,
        "round_to": args.round_to,
        "source_run": args.source_run,
        "outlier_margin_mm": OUTLIER_MARGIN_MM,
    }

    logger.info("=" * 70)
    logger.info("픽셀 좌표 -> mm 변환 파이프라인 (GB1, 10단계 최적화)")
    logger.info("=" * 70)
    logger.info(f"파이프라인: Step 0(Calibration) -> Step 1(Raw 통계) -> "
                f"Step 2(px->mm) -> Step 3(반올림)")
    logger.info(f"           Step 4(중복제거) -> Step 5(대각선필터) -> "
                f"Step 6(공선병합) -> Step 7(그리드스냅)")
    logger.info(f"           Step 8(검증) -> Step 9(벽체 통계)")

    # =========================================================================
    # Calibration 모드 결정
    # =========================================================================
    calib_mode = None
    global_calib = None
    calib_map_data = {}
    default_scale = args.default_scale
    calib_source_name = "auto"

    if args.calibration_map:
        # MAP 모드: 이미지별 매핑 (수동+자동 혼합)
        calib_mode = "map"
        map_path = Path(args.calibration_map)
        if not map_path.is_absolute():
            map_path = SCRIPT_DIR / map_path
        map_path = map_path.resolve()
        if not map_path.exists():
            logger.error(f"calibration_map.json을 찾을 수 없습니다: {map_path}")
            sys.exit(1)
        with open(map_path, "r", encoding="utf-8") as f:
            calib_map_data = json.load(f)
        default_scale = calib_map_data.get("default_scale_mm_per_px", default_scale)
        registered = len(calib_map_data.get("images", {}))
        logger.info(f"캘리브레이션 모드: MAP (이미지별 매핑)")
        logger.info(f"  매핑 파일: {map_path.name}")
        logger.info(f"  수동 등록: {registered}개, 나머지: 자동 (scale={default_scale}mm/px)")
        calib_source_name = f"map:{map_path.name}"

    elif args.calibration:
        # SINGLE 모드: 전체 이미지에 동일 캘리브레이션
        calib_mode = "single"
        calib_path = Path(args.calibration)
        if not calib_path.is_absolute():
            calib_path = SCRIPT_DIR / calib_path
        calib_path = calib_path.resolve()
        if not calib_path.exists():
            logger.error(f"calibration.json을 찾을 수 없습니다: {calib_path}")
            sys.exit(1)
        logger.info("-" * 70)
        logger.info("[Global Step 0] Calibration 로드 (단일 모드)")
        global_calib = step0_load_calibration(calib_path, SCRIPT_DIR)
        calib_source_name = calib_path.name

    else:
        # AUTO 모드: 전체 이미지 자동 캘리브레이션
        calib_mode = "auto"
        logger.info(f"캘리브레이션 모드: AUTO (전체 자동)")
        logger.info(f"  기본 스케일: {default_scale} mm/px")
        calib_source_name = f"auto(scale={default_scale})"

    # 소스 run 해석
    source_run_dir = resolve_source_run(args.source_run)
    logger.info(f"소스 run: {source_run_dir.name}")

    # line_segments.json 수집
    line_segments_files = find_line_segments(source_run_dir, args.image)
    if not line_segments_files:
        logger.error(f"line_segments.json을 찾을 수 없습니다: {source_run_dir}")
        sys.exit(1)
    logger.info(f"입력 이미지: {len(line_segments_files)}장")

    # run 폴더 생성
    run_dir, run_id, folder_name = create_run_folder(RUNS_DIR, params, args.tag)
    logger.info(f"출력 폴더: {run_dir}")
    logger.info("=" * 70)

    # =========================================================================
    # 이미지별 처리
    # =========================================================================
    total_start = time.time()
    all_results = {}
    calib_summary = {}  # 이미지별 캘리브레이션 요약

    for i, (img_name, json_path) in enumerate(line_segments_files, 1):
        logger.info(f"[{i}/{len(line_segments_files)}] {img_name}")
        logger.info("-" * 50)

        # Per-image calibration 결정
        img_calib, mode_str = resolve_calibration_for_image(
            img_name, json_path, calib_mode,
            global_calib, calib_map_data, default_scale
        )
        logger.info(f"  캘리브레이션: {mode_str}")
        calib_summary[img_name] = mode_str

        stats = process_single_image(img_name, json_path, run_dir, img_calib, params)
        if stats is not None:
            all_results[img_name] = stats
        logger.info("")

    total_time = time.time() - total_start

    # config.json 저장
    save_config(run_dir, run_id, folder_name, args.tag, params,
                calib_source_name, source_run_dir.name, all_results, total_time)

    # 요약 출력
    logger.info("=" * 70)
    logger.info(f"전체 완료: {len(all_results)}장 처리, {total_time:.1f}초 소요")
    logger.info(f"결과 위치: {run_dir}")
    logger.info(f"캘리브레이션: {calib_source_name}")
    logger.info("-" * 40)
    logger.info(f"{'이미지':<40} {'캘리브':>10} {'원본':>4} {'중복':>4} {'대각':>4} {'병합':>4} {'스냅':>4} {'정상':>4} {'이상':>4} {'길이(m)':>8}")
    logger.info("-" * 110)
    for name, stats in all_results.items():
        cal_mode = "수동" if "수동" in calib_summary.get(name, "") else "자동"
        logger.info(f"  {name:<38} "
                     f"{cal_mode:>10} "
                     f"{stats['total_segments']:>4} "
                     f"{stats['after_dedup']:>4} "
                     f"{stats['after_diag_filter']:>4} "
                     f"{stats['after_collinear_merge']:>4} "
                     f"{stats['after_grid_snap']:>4} "
                     f"{stats['in_bounds']:>4} "
                     f"{stats['outliers']:>4} "
                     f"{stats['total_wall_length_m']:>8}")
    logger.info("=" * 70)
    logger.info(f"각 이미지별 step0~step9 JSON 파일을 확인하세요.")
