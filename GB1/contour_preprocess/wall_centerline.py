"""
wall_centerline.py - 벽체 세그멘테이션 → 1픽셀 중심선 추출 파이프라인 (GB1 개선 버전)

DH1 파이프라인을 기반으로 7단계로 확장하고 각 단계 알고리즘을 개선한 버전.

파이프라인:
  Stage 0: 적응적 소형 연결 요소 제거 (이미지별 자동 임계값)
  Stage 1: 거리 변환 기반 얇은 노이즈 제거
  Stage 2: 모폴로지 닫힘 + 열림 (틈 연결 후 인접 벽 분리)
  Stage 3: 컨투어 계층 기반 공극 채우기
  Stage 4: 골격화 (Zhang-Suen thinning)
  Stage 5: 토폴로지 인식 가지치기 (branch length 기반)
  Stage 6: 교차점 정리 (T/L 교차점 1px 세밀화)

DH1 대비 개선 사항:
  - Stage 0: 고정 면적 → 적응적 비율 기반 임계값
  - Stage 2: 닫힘만 → 닫힘+열림 2단계 (인접 벽 분리)
  - Stage 3: 역상 연결 요소 → 컨투어 계층 기반 (중첩 구멍 정확 감지)
  - Stage 5: 단순 끝점 제거 → 토폴로지 인식 (분기점까지 거리 기반)
  - Stage 6: 신규 — 교차점 2-3px 아티팩트 정리

사용법:
  python contour_preprocess/wall_centerline.py
  python contour_preprocess/wall_centerline.py --tag "gb1_baseline"

결과:
  contour_preprocess/runs/run_001_<params>/
    ├── config.json
    ├── ImageName/
    │   ├── input.png
    │   ├── step0_component_filter.png
    │   ├── step1_dist_noise_removal.png
    │   ├── step2_morpho_close_open.png
    │   ├── step3_void_fill.png
    │   ├── step4_skeleton.png
    │   ├── step5_topo_prune.png
    │   └── step6_junction_refine.png
    └── ...
"""

import cv2
import numpy as np
import logging
import sys
import json
import argparse
import time
import platform
from pathlib import Path
from collections import deque

# =============================================================================
# ★★★ 사용자 설정 영역 (USER CONFIGURATION) ★★★
# 매개변수를 변경한 후 재실행하면 새로운 run 폴더가 자동 생성됩니다.
# =============================================================================

# Stage 0: 적응적 소형 연결 요소 제거
# 전체 흰색 면적 대비 이 비율 미만인 연결 요소를 제거합니다.
# 이미지 해상도와 벽 밀도에 따라 자동 조정됩니다.
MIN_COMPONENT_RATIO = 0.001  # ← 수정 가능 (0.1%)
# 적응적 계산의 최소 하한값 (너무 작은 임계값 방지)
MIN_COMPONENT_AREA_FLOOR = 200  # ← 수정 가능

# Stage 1: 거리 변환 필터
# 벽 반두께(half-thickness)가 이 값 미만인 픽셀을 제거합니다.
MIN_WALL_HALF_THICKNESS = 3  # ← 수정 가능

# Stage 2: 모폴로지 닫힘 + 열림
# 닫힘(CLOSE) 커널: 벽체 틈 연결용
CLOSING_KERNEL_SIZE = 5  # ← 수정 가능
# 열림(OPEN) 커널: 인접 벽 분리용 (0이면 열림 비활성화)
OPENING_KERNEL_SIZE = 3  # ← 수정 가능

# Stage 3: 컨투어 계층 기반 공극 채우기
# 면적이 이 값 이하인 내부 윤곽선(구멍)을 채웁니다.
MAX_VOID_AREA = 200  # ← 수정 가능

# Stage 5: 토폴로지 인식 가지치기
# 분기점(junction)에서 끝점(endpoint)까지의 거리가 이 값(px) 이하인 가지를 제거합니다.
MAX_SPUR_LENGTH = 20  # ← 수정 가능

# Stage 6: 교차점 정리
# 교차점(3+ 이웃) 주변에서 이 반경(px) 내의 두꺼운 영역을 1px로 세밀화합니다.
JUNCTION_REFINE_RADIUS = 3  # ← 수정 가능

# =============================================================================
# ★★★ 사용자 설정 영역 끝 ★★★
# =============================================================================


# -----------------------------------------------------------------------------
# 시스템 설정 (일반적으로 수정 불필요)
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "input_wall"
RUNS_DIR = SCRIPT_DIR / "runs"

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("WallCenterline_GB1")

# 8방향 이웃 오프셋 (row, col)
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)]


# =============================================================================
# 파이프라인 Stage 함수들
# =============================================================================

def stage0_adaptive_component_filter(img, ratio, area_floor):
    """Stage 0: 적응적 면적 필터로 소형 연결 요소를 제거한다.

    전체 흰색 면적의 ratio 비율을 임계값으로 사용하되,
    area_floor 이하로 내려가지 않도록 한다.
    """
    total_white = int(np.count_nonzero(img))
    adaptive_threshold = max(int(total_white * ratio), area_floor)
    logger.info(f"    적응적 임계값: {adaptive_threshold}px "
                f"(전체 흰색 {total_white}px × {ratio} = {int(total_white * ratio)}, "
                f"하한 {area_floor})")

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    result = np.zeros_like(img)
    kept = 0
    for i in range(1, num_labels):  # 0 = background
        if stats[i, cv2.CC_STAT_AREA] >= adaptive_threshold:
            result[labels == i] = 255
            kept += 1
    logger.info(f"    연결 요소: {num_labels - 1}개 중 {kept}개 유지")
    return result


def stage1_distance_transform_filter(img, min_half_thickness):
    """Stage 1: 거리 변환으로 얇은 노이즈를 제거하고 원래 두께로 복원한다."""
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    core = np.uint8(dist >= min_half_thickness) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * min_half_thickness + 1, 2 * min_half_thickness + 1))
    dilated = cv2.dilate(core, kernel, iterations=1)
    result = cv2.bitwise_and(img, dilated)
    return result


def stage2_morpho_close_open(img, closing_size, opening_size):
    """Stage 2: 모폴로지 닫힘(틈 메움) + 열림(인접 벽 분리).

    닫힘: dilation → erosion (작은 틈을 메움)
    열림: erosion → dilation (얇은 연결부 끊어 인접 벽 분리)
    """
    # 닫힘
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (closing_size, closing_size))
    result = cv2.morphologyEx(img, cv2.MORPH_CLOSE, close_kernel)

    # 열림 (활성화된 경우만)
    if opening_size > 0:
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (opening_size, opening_size))
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, open_kernel)

    return result


def stage3_fill_voids_contour(img, max_void_area):
    """Stage 3: 컨투어 계층 기반 공극 채우기.

    cv2.findContours(RETR_CCOMP)로 2레벨 계층 구조를 분석하여,
    내부 윤곽선(구멍)만 정확히 식별하고 면적 조건에 따라 채운다.
    """
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return img

    result = img.copy()
    filled_count = 0

    # hierarchy[0][i] = [next, prev, child, parent]
    # 내부 윤곽선 = parent가 있는(>= 0) 윤곽선
    for i in range(len(contours)):
        parent = hierarchy[0][i][3]
        if parent >= 0:
            # 이 윤곽선은 내부 구멍
            area = cv2.contourArea(contours[i])
            if area <= max_void_area:
                cv2.drawContours(result, contours, i, 255, -1)  # 채우기
                filled_count += 1

    logger.info(f"    컨투어 기반 공극 채우기: {filled_count}개 채움 (≤ {max_void_area}px)")
    return result


def stage4_skeletonize(img):
    """Stage 4: Zhang-Suen 골격화로 1픽셀 중심선을 추출한다."""
    try:
        skeleton = cv2.ximgproc.thinning(img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except AttributeError:
        logger.warning("cv2.ximgproc 사용 불가 → skimage.morphology.skeletonize 폴백")
        from skimage.morphology import skeletonize
        binary = img > 0
        skeleton = np.uint8(skeletonize(binary)) * 255
    _, skeleton = cv2.threshold(skeleton, 127, 255, cv2.THRESH_BINARY)
    return skeleton


def _get_neighbor_count(skeleton):
    """각 스켈레톤 픽셀의 8-연결 이웃 수를 계산한다."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    binary = (skeleton > 0).astype(np.uint8)
    neighbor_count = cv2.filter2D(binary, -1, kernel)
    return neighbor_count * binary


def stage5_topo_prune(skeleton, max_spur_length):
    """Stage 5: 토폴로지 인식 가지치기.

    각 끝점(이웃 1개)에서 분기점(이웃 3개+)까지의 거리를 BFS로 측정하여,
    그 거리가 max_spur_length 이하인 가지만 제거한다.
    중요한 벽 끝부분은 보존된다.
    """
    result = skeleton.copy()
    h, w = result.shape
    pruned_total = 0

    # 반복적으로 수행 (제거 후 새로운 끝점이 생길 수 있음)
    for iteration in range(5):
        neighbor_count = _get_neighbor_count(result)
        binary = (result > 0).astype(np.uint8)

        endpoints = np.argwhere((binary > 0) & (neighbor_count == 1))
        if len(endpoints) == 0:
            break

        pruned_this_iter = 0
        for ep_r, ep_c in endpoints:
            # 이 끝점에서 분기점까지 BFS로 거리 측정
            branch_pixels = _trace_branch(result, ep_r, ep_c, max_spur_length)
            if branch_pixels is not None:
                # 짧은 가지 → 제거
                for r, c in branch_pixels:
                    result[r, c] = 0
                pruned_this_iter += len(branch_pixels)

        pruned_total += pruned_this_iter
        if pruned_this_iter == 0:
            break
        logger.info(f"    가지치기 반복 {iteration + 1}: {pruned_this_iter}px 제거")

    logger.info(f"    토폴로지 가지치기 완료: 총 {pruned_total}px 제거")
    return result


def _trace_branch(skeleton, start_r, start_c, max_length):
    """끝점에서 시작하여 분기점까지 추적한다.

    분기점까지의 거리가 max_length 이하이면 경로 픽셀 리스트를 반환,
    그렇지 않으면 None을 반환한다.
    """
    h, w = skeleton.shape
    binary = (skeleton > 0).astype(np.uint8)

    # 이웃 수 맵
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    nc = cv2.filter2D(binary, -1, kernel) * binary

    path = [(start_r, start_c)]
    visited = {(start_r, start_c)}
    cr, cc = start_r, start_c

    for step in range(max_length):
        found_next = False
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc_val = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc_val < w and binary[nr, nc_val] > 0:
                if (nr, nc_val) not in visited:
                    neighbor_of_next = nc[nr, nc_val]
                    if neighbor_of_next >= 3:
                        # 분기점에 도달 → 이 가지는 짧은 스퍼
                        return path  # 분기점 자체는 제거하지 않음
                    path.append((nr, nc_val))
                    visited.add((nr, nc_val))
                    cr, cc = nr, nc_val
                    found_next = True
                    break
        if not found_next:
            # 막다른 곳이거나 이미 방문한 곳 → 고립된 짧은 선분
            if len(path) <= max_length:
                return path
            return None

    # max_length에 도달했지만 분기점을 찾지 못함 → 제거하지 않음
    return None


def stage6_junction_refine(skeleton, radius):
    """Stage 6: 교차점(3+ 이웃) 주변의 두꺼운 영역을 1px로 세밀화한다.

    교차점 주변 radius 내에서 국소적으로 재스켈레톤화를 수행하여
    T/L 교차점의 2-3px 아티팩트를 정리한다.
    """
    h, w = skeleton.shape
    neighbor_count = _get_neighbor_count(skeleton)
    binary = (skeleton > 0).astype(np.uint8)

    # 교차점 위치 찾기
    junctions = np.argwhere((binary > 0) & (neighbor_count >= 3))
    if len(junctions) == 0:
        logger.info("    교차점 없음 — 건너뜀")
        return skeleton

    # 교차점 주변 마스크 생성
    junction_mask = np.zeros((h, w), dtype=np.uint8)
    for r, c in junctions:
        junction_mask[r, c] = 255

    # 교차점 영역 확장 (radius 만큼)
    dilate_size = 2 * radius + 1
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    junction_region = cv2.dilate(junction_mask, dilate_kernel, iterations=1)

    # 교차점 영역 내의 스켈레톤만 추출
    local_skeleton = cv2.bitwise_and(skeleton, junction_region)

    # 교차점 영역을 원본 벽 두께로 복원 후 재스켈레톤화
    # 복원: 스켈레톤 → dilate로 두께 복원
    restore_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    restored = cv2.dilate(local_skeleton, restore_kernel, iterations=1)

    # 재스켈레톤화
    try:
        refined = cv2.ximgproc.thinning(restored, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except AttributeError:
        from skimage.morphology import skeletonize
        refined = np.uint8(skeletonize(restored > 0)) * 255

    # 결과 합성: 교차점 영역은 refined 사용, 나머지는 원본 유지
    result = skeleton.copy()
    # 교차점 영역의 원본 제거
    result[junction_region > 0] = 0
    # refined로 대체
    result = cv2.bitwise_or(result, refined)

    # 최종 이진화 보장
    _, result = cv2.threshold(result, 127, 255, cv2.THRESH_BINARY)

    refined_junctions = len(junctions)
    logger.info(f"    교차점 정리: {refined_junctions}개 교차점 주변 세밀화 완료")
    return result


# =============================================================================
# 유틸리티 함수들
# =============================================================================

def get_all_params():
    """현재 설정된 모든 매개변수를 딕셔너리로 반환한다."""
    return {
        "MIN_COMPONENT_RATIO": MIN_COMPONENT_RATIO,
        "MIN_COMPONENT_AREA_FLOOR": MIN_COMPONENT_AREA_FLOOR,
        "MIN_WALL_HALF_THICKNESS": MIN_WALL_HALF_THICKNESS,
        "CLOSING_KERNEL_SIZE": CLOSING_KERNEL_SIZE,
        "OPENING_KERNEL_SIZE": OPENING_KERNEL_SIZE,
        "MAX_VOID_AREA": MAX_VOID_AREA,
        "MAX_SPUR_LENGTH": MAX_SPUR_LENGTH,
        "JUNCTION_REFINE_RADIUS": JUNCTION_REFINE_RADIUS,
    }


def build_param_summary(params):
    """매개변수를 폴더 이름용 약어 문자열로 변환한다."""
    return (
        f"R{params['MIN_COMPONENT_RATIO']}"
        f"_T{params['MIN_WALL_HALF_THICKNESS']}"
        f"_C{params['CLOSING_KERNEL_SIZE']}"
        f"_O{params['OPENING_KERNEL_SIZE']}"
        f"_V{params['MAX_VOID_AREA']}"
        f"_S{params['MAX_SPUR_LENGTH']}"
        f"_J{params['JUNCTION_REFINE_RADIUS']}"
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


def count_white_pixels(img):
    """이미지의 흰색 픽셀 수를 반환한다."""
    return int(np.count_nonzero(img))


def save_config(run_dir, run_id, folder_name, tag, params, results, total_time):
    """config.json을 저장한다."""
    config = {
        "run_id": run_id,
        "run_folder": folder_name,
        "tag": tag,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pipeline_version": "GB1",
        "pipeline_stages": 7,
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

def process_single_image(img_path, output_dir, params):
    """단일 이미지에 대해 7단계 파이프라인을 실행한다."""
    t0 = time.time()
    img_name = Path(img_path).stem
    img_out_dir = output_dir / img_name
    img_out_dir.mkdir(parents=True, exist_ok=True)

    # 입력 이미지 로드 (그레이스케일)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        logger.error(f"이미지 로드 실패: {img_path}")
        return None

    # 이진화
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # 입력 복사본 저장
    cv2.imwrite(str(img_out_dir / "input.png"), img)

    stats = {"input_white_px": count_white_pixels(img)}

    # Stage 0: 적응적 소형 연결 요소 제거
    logger.info(f"  [Stage 0] 적응적 소형 연결 요소 제거 "
                f"(ratio={params['MIN_COMPONENT_RATIO']}, floor={params['MIN_COMPONENT_AREA_FLOOR']})")
    img = stage0_adaptive_component_filter(img, params["MIN_COMPONENT_RATIO"],
                                           params["MIN_COMPONENT_AREA_FLOOR"])
    cv2.imwrite(str(img_out_dir / "step0_component_filter.png"), img)
    stats["step0_white_px"] = count_white_pixels(img)

    # Stage 1: 거리 변환 필터
    logger.info(f"  [Stage 1] 거리 변환 노이즈 제거 "
                f"(min_half_thickness={params['MIN_WALL_HALF_THICKNESS']})")
    img = stage1_distance_transform_filter(img, params["MIN_WALL_HALF_THICKNESS"])
    cv2.imwrite(str(img_out_dir / "step1_dist_noise_removal.png"), img)
    stats["step1_white_px"] = count_white_pixels(img)

    # Stage 2: 모폴로지 닫힘 + 열림
    logger.info(f"  [Stage 2] 모폴로지 닫힘+열림 "
                f"(close={params['CLOSING_KERNEL_SIZE']}, open={params['OPENING_KERNEL_SIZE']})")
    img = stage2_morpho_close_open(img, params["CLOSING_KERNEL_SIZE"],
                                   params["OPENING_KERNEL_SIZE"])
    cv2.imwrite(str(img_out_dir / "step2_morpho_close_open.png"), img)
    stats["step2_white_px"] = count_white_pixels(img)

    # Stage 3: 컨투어 계층 기반 공극 채우기
    logger.info(f"  [Stage 3] 컨투어 기반 공극 채우기 "
                f"(max_void_area={params['MAX_VOID_AREA']})")
    img = stage3_fill_voids_contour(img, params["MAX_VOID_AREA"])
    cv2.imwrite(str(img_out_dir / "step3_void_fill.png"), img)
    stats["step3_white_px"] = count_white_pixels(img)

    # Stage 4: 골격화
    logger.info(f"  [Stage 4] Zhang-Suen 골격화")
    img = stage4_skeletonize(img)
    cv2.imwrite(str(img_out_dir / "step4_skeleton.png"), img)
    stats["step4_white_px"] = count_white_pixels(img)

    # Stage 5: 토폴로지 인식 가지치기
    logger.info(f"  [Stage 5] 토폴로지 인식 가지치기 "
                f"(max_spur_length={params['MAX_SPUR_LENGTH']})")
    img = stage5_topo_prune(img, params["MAX_SPUR_LENGTH"])
    cv2.imwrite(str(img_out_dir / "step5_topo_prune.png"), img)
    stats["step5_white_px"] = count_white_pixels(img)

    # Stage 6: 교차점 정리
    logger.info(f"  [Stage 6] 교차점 정리 "
                f"(radius={params['JUNCTION_REFINE_RADIUS']})")
    img = stage6_junction_refine(img, params["JUNCTION_REFINE_RADIUS"])
    # 최종 이진화 보장
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(str(img_out_dir / "step6_junction_refine.png"), img)
    stats["step6_white_px"] = count_white_pixels(img)

    elapsed = time.time() - t0
    stats["processing_time_ms"] = round(elapsed * 1000)
    logger.info(f"  완료: {img_name} ({elapsed:.1f}초)")

    return stats


# =============================================================================
# CLI 인자 파서
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="벽체 세그멘테이션 → 1픽셀 중심선 추출 파이프라인 (GB1 개선 버전)"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="run 폴더에 추가할 선택적 태그 (예: --tag gb1_baseline)"
    )
    parser.add_argument(
        "--input-dir", type=str, default=None,
        help="입력 디렉토리 경로 (기본: input_wall/)"
    )
    return parser.parse_args()


# =============================================================================
# 메인 실행
# =============================================================================

if __name__ == "__main__":
    args = parse_args()
    params = get_all_params()

    logger.info("=" * 70)
    logger.info("벽체 중심선 추출 파이프라인 (GB1 개선 버전)")
    logger.info("=" * 70)
    logger.info(f"매개변수: {json.dumps(params, indent=2)}")

    # 입력 이미지 수집
    actual_input_dir = Path(args.input_dir) if args.input_dir else INPUT_DIR
    input_images = sorted(actual_input_dir.glob("*.png"))
    if not input_images:
        logger.error(f"입력 이미지가 없습니다: {actual_input_dir}")
        sys.exit(1)
    logger.info(f"입력 이미지: {len(input_images)}장")

    # run 폴더 생성
    run_dir, run_id, folder_name = create_run_folder(RUNS_DIR, params, args.tag)
    logger.info(f"출력 폴더: {run_dir}")
    logger.info("-" * 70)

    # 전체 처리
    total_start = time.time()
    all_results = {}

    for i, img_path in enumerate(input_images, 1):
        logger.info(f"[{i}/{len(input_images)}] {img_path.stem}")
        stats = process_single_image(img_path, run_dir, params)
        if stats is not None:
            all_results[img_path.stem] = stats

    total_time = time.time() - total_start

    # config.json 저장
    save_config(run_dir, run_id, folder_name, args.tag, params, all_results, total_time)

    logger.info("=" * 70)
    logger.info(f"전체 완료: {len(all_results)}장 처리, {total_time:.1f}초 소요")
    logger.info(f"결과 위치: {run_dir}")
    logger.info("=" * 70)
