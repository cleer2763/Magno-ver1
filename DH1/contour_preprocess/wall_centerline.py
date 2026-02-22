"""
wall_centerline.py - 벽체 세그멘테이션 → 1픽셀 중심선 추출 파이프라인

STR 모델의 벽체 세그멘테이션 결과(흰색 벽체, 검정 배경)를 6단계 처리하여
1픽셀 두께의 벽 중심선을 추출합니다.

파이프라인:
  Stage 0: 소형 연결 요소 제거 (노이즈 blob 제거)
  Stage 1: 거리 변환 기반 얇은 노이즈 제거
  Stage 2: 모폴로지 닫힘 (벽체 틈 연결)
  Stage 3: 벽 내부 공극 채우기 (역상 연결 요소 분석)
  Stage 4: 골격화 (Zhang-Suen thinning)
  Stage 5: 잔가지 가지치기 (spur pruning)

사용법:
  python contour_preprocess/wall_centerline.py
  python contour_preprocess/wall_centerline.py --tag "baseline"

결과:
  contour_preprocess/runs/run_001_A500_T3_C5_V200_P10x3/
    ├── config.json
    ├── ImageName/
    │   ├── input.png
    │   ├── step0_component_filter.png
    │   ├── step1_dist_noise_removal.png
    │   ├── step2_morpho_closing.png
    │   ├── step3_void_fill.png
    │   ├── step4_skeleton.png
    │   └── step5_centerline.png
    └── ...
"""

import cv2
import numpy as np
import logging
import sys
import os
import json
import argparse
import time
import platform
from pathlib import Path

# =============================================================================
# ★★★ 사용자 설정 영역 (USER CONFIGURATION) ★★★
# 매개변수를 변경한 후 재실행하면 새로운 run 폴더가 자동 생성됩니다.
# =============================================================================

# Stage 0: 소형 연결 요소 제거
# 면적(픽셀 수)이 이 값 미만인 연결 요소를 제거합니다.
# 값이 클수록 더 큰 노이즈 blob도 제거됩니다.
MIN_COMPONENT_AREA = 500  # ← 수정 가능

# Stage 1: 거리 변환 필터
# 벽 반두께(half-thickness)가 이 값 미만인 픽셀을 제거합니다.
# 값이 클수록 더 두꺼운 노이즈까지 제거하지만 얇은 벽도 사라질 수 있습니다.
MIN_WALL_HALF_THICKNESS = 3  # ← 수정 가능

# Stage 2: 모폴로지 닫힘 (MORPH_CLOSE)
# 커널 크기가 클수록 더 넓은 틈을 메우지만, 인접한 벽이 합쳐질 수 있습니다.
CLOSING_KERNEL_SIZE = 5  # ← 수정 가능

# Stage 3: 벽 내부 공극 채우기
# 면적이 이 값 이하인 검정 영역(구멍)을 채웁니다.
# 방/복도 등 큰 영역은 유지됩니다.
MAX_VOID_AREA = 200  # ← 수정 가능

# Stage 5: 잔가지 가지치기
# PRUNING_LENGTH: 한 iteration당 제거할 끝점 픽셀 수
# PRUNING_ITERATIONS: 가지치기 반복 횟수
PRUNING_LENGTH = 10  # ← 수정 가능
PRUNING_ITERATIONS = 3  # ← 수정 가능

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
logger = logging.getLogger("WallCenterline")


# =============================================================================
# 파이프라인 Stage 함수들
# =============================================================================

def stage0_remove_small_components(img, min_area):
    """Stage 0: 면적이 min_area 미만인 연결 요소를 제거한다."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    result = np.zeros_like(img)
    for i in range(1, num_labels):  # 0 = background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            result[labels == i] = 255
    return result


def stage1_distance_transform_filter(img, min_half_thickness):
    """Stage 1: 거리 변환으로 얇은 노이즈를 제거하고 원래 두께로 복원한다."""
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    # 벽의 코어 추출 (반두께 이상인 부분만)
    core = np.uint8(dist >= min_half_thickness) * 255
    # 코어를 원래 두께로 dilate
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * min_half_thickness + 1, 2 * min_half_thickness + 1))
    dilated = cv2.dilate(core, kernel, iterations=1)
    # 원본과 AND → 원래 벽 경계 보존
    result = cv2.bitwise_and(img, dilated)
    return result


def stage2_morphological_closing(img, kernel_size):
    """Stage 2: 모폴로지 닫힘으로 벽체 틈을 연결한다."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    result = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    return result


def stage3_fill_voids(img, max_void_area):
    """Stage 3: 벽 내부 공극을 채운다 (역상 연결 요소 분석)."""
    # 이미지 반전: 검정 영역(구멍)이 흰색으로
    inverted = cv2.bitwise_not(img)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)

    result = img.copy()
    for i in range(1, num_labels):  # 0 = 반전 배경(=원본의 벽)
        area = stats[i, cv2.CC_STAT_AREA]
        if area <= max_void_area:
            # 작은 구멍 = 벽 내부 공극 → 채움 (흰색으로)
            result[labels == i] = 255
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
    # 스켈레톤 출력 이진화 보장 (HoughLinesP 호환: 0 또는 255만 허용)
    _, skeleton = cv2.threshold(skeleton, 127, 255, cv2.THRESH_BINARY)
    return skeleton


def _find_endpoints(skeleton):
    """골격 이미지에서 끝점(이웃 1개)의 좌표를 반환한다."""
    # 3x3 이웃 수 계산
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D((skeleton > 0).astype(np.uint8), -1, kernel)
    # 끝점 = 골격 픽셀이면서 이웃이 정확히 1개
    endpoints = np.argwhere((skeleton > 0) & (neighbor_count == 1))
    return endpoints  # shape: (N, 2), 각 행은 (row, col)


def stage5_prune_spurs(skeleton, prune_length, iterations):
    """Stage 5: 잔가지(spur)를 반복적으로 제거한다."""
    result = skeleton.copy()
    for it in range(iterations):
        changed = False
        for step in range(prune_length):
            endpoints = _find_endpoints(result)
            if len(endpoints) == 0:
                break
            for r, c in endpoints:
                result[r, c] = 0
            changed = True
        if not changed:
            break
    return result


# =============================================================================
# 유틸리티 함수들
# =============================================================================

def get_all_params():
    """현재 설정된 모든 매개변수를 딕셔너리로 반환한다."""
    return {
        "MIN_COMPONENT_AREA": MIN_COMPONENT_AREA,
        "MIN_WALL_HALF_THICKNESS": MIN_WALL_HALF_THICKNESS,
        "CLOSING_KERNEL_SIZE": CLOSING_KERNEL_SIZE,
        "MAX_VOID_AREA": MAX_VOID_AREA,
        "PRUNING_LENGTH": PRUNING_LENGTH,
        "PRUNING_ITERATIONS": PRUNING_ITERATIONS,
    }


def build_param_summary(params):
    """매개변수를 폴더 이름용 약어 문자열로 변환한다."""
    return (
        f"A{params['MIN_COMPONENT_AREA']}"
        f"_T{params['MIN_WALL_HALF_THICKNESS']}"
        f"_C{params['CLOSING_KERNEL_SIZE']}"
        f"_V{params['MAX_VOID_AREA']}"
        f"_P{params['PRUNING_LENGTH']}x{params['PRUNING_ITERATIONS']}"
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
    """단일 이미지에 대해 6단계 파이프라인을 실행한다."""
    t0 = time.time()
    img_name = Path(img_path).stem
    img_out_dir = output_dir / img_name
    img_out_dir.mkdir(parents=True, exist_ok=True)

    # 입력 이미지 로드 (그레이스케일)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        logger.error(f"이미지 로드 실패: {img_path}")
        return None

    # 이진화 (혹시 그레이스케일이 아닌 경우 대비)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # 입력 복사본 저장
    cv2.imwrite(str(img_out_dir / "input.png"), img)

    stats = {"input_white_px": count_white_pixels(img)}

    # Stage 0: 소형 연결 요소 제거
    logger.info(f"  [Stage 0] 소형 연결 요소 제거 (min_area={params['MIN_COMPONENT_AREA']})")
    img = stage0_remove_small_components(img, params["MIN_COMPONENT_AREA"])
    cv2.imwrite(str(img_out_dir / "step0_component_filter.png"), img)
    stats["step0_white_px"] = count_white_pixels(img)

    # Stage 1: 거리 변환 필터
    logger.info(f"  [Stage 1] 거리 변환 노이즈 제거 (min_half_thickness={params['MIN_WALL_HALF_THICKNESS']})")
    img = stage1_distance_transform_filter(img, params["MIN_WALL_HALF_THICKNESS"])
    cv2.imwrite(str(img_out_dir / "step1_dist_noise_removal.png"), img)
    stats["step1_white_px"] = count_white_pixels(img)

    # Stage 2: 모폴로지 닫힘
    logger.info(f"  [Stage 2] 모폴로지 닫힘 (kernel_size={params['CLOSING_KERNEL_SIZE']})")
    img = stage2_morphological_closing(img, params["CLOSING_KERNEL_SIZE"])
    cv2.imwrite(str(img_out_dir / "step2_morpho_closing.png"), img)
    stats["step2_white_px"] = count_white_pixels(img)

    # Stage 3: 공극 채우기
    logger.info(f"  [Stage 3] 벽 내부 공극 채우기 (max_void_area={params['MAX_VOID_AREA']})")
    img = stage3_fill_voids(img, params["MAX_VOID_AREA"])
    cv2.imwrite(str(img_out_dir / "step3_void_fill.png"), img)
    stats["step3_white_px"] = count_white_pixels(img)

    # Stage 4: 골격화
    logger.info(f"  [Stage 4] Zhang-Suen 골격화")
    img = stage4_skeletonize(img)
    cv2.imwrite(str(img_out_dir / "step4_skeleton.png"), img)
    stats["step4_white_px"] = count_white_pixels(img)

    # Stage 5: 잔가지 가지치기
    logger.info(f"  [Stage 5] 잔가지 가지치기 (length={params['PRUNING_LENGTH']}, iter={params['PRUNING_ITERATIONS']})")
    img = stage5_prune_spurs(img, params["PRUNING_LENGTH"], params["PRUNING_ITERATIONS"])
    # 최종 이진화 보장 (0 또는 255만 존재하도록)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(str(img_out_dir / "step5_centerline.png"), img)
    stats["step5_white_px"] = count_white_pixels(img)

    elapsed = time.time() - t0
    stats["processing_time_ms"] = round(elapsed * 1000)
    logger.info(f"  완료: {img_name} ({elapsed:.1f}초)")

    return stats


# =============================================================================
# CLI 인자 파서
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="벽체 세그멘테이션 → 1픽셀 중심선 추출 파이프라인"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="run 폴더에 추가할 선택적 태그 (예: --tag baseline)"
    )
    return parser.parse_args()


# =============================================================================
# 메인 실행
# =============================================================================

if __name__ == "__main__":
    args = parse_args()
    params = get_all_params()

    logger.info("=" * 70)
    logger.info("벽체 중심선 추출 파이프라인")
    logger.info("=" * 70)
    logger.info(f"매개변수: {json.dumps(params, indent=2)}")

    # 입력 이미지 수집
    input_images = sorted(INPUT_DIR.glob("*.png"))
    if not input_images:
        logger.error(f"입력 이미지가 없습니다: {INPUT_DIR}")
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
