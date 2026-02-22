"""
Boundary Model Inference for GB1 Pipeline
==========================================
boundary_best.pth (DeepLabV3PlusMT)를 사용하여 원본 도면에서
개선된 벽체 마스크를 생성한다.

기존 STR 모델 대비 장점:
  - Edge head: 벽 경계선을 명시적으로 검출
  - Distance head: 벽 두께/중심 정보 학습
  - Boundary loss: 경계 정확도 향상

출력:
  - 벽체 마스크 (4960x3488, STR 마스크와 동일 해상도)
  - Edge 예측 맵
  - Distance 예측 맵
  - STR 마스크와 비교 시각화

실행:
  python GB1/boundary_inference.py
  python GB1/boundary_inference.py --image digeut_plan_floor1 --tag test
  python GB1/boundary_inference.py --max-size 2048 --ero-radius 2
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from skimage.morphology import remove_small_objects
from skimage.measure import label

# ── contour 프로젝트에서 모델 임포트 ──
CONTOUR_TRAINING_DIR = Path(r"C:\Users\cleer_17x8mg5\OneDrive\Desktop\contour\training")
sys.path.insert(0, str(CONTOUR_TRAINING_DIR))
from models.deeplabv3_boundary import DeepLabV3PlusMT

# ── 경로 상수 ──
GB1_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GB1_DIR.parent

CHECKPOINT_PATH = CONTOUR_TRAINING_DIR / "checkpoints" / "boundary_best.pth"
ORIGINAL_IMAGES_DIR = PROJECT_ROOT.parent / "FloorPlanSegNet" / "input"
STR_MASKS_DIR = GB1_DIR / "contour_preprocess" / "input_wall"
RUNS_DIR = GB1_DIR / "boundary_inference_runs"
FUSED_OUTPUT_DIR = GB1_DIR / "contour_preprocess" / "input_wall_fused"

# ── STR 마스크 해상도 (모든 STR 마스크가 이 해상도) ──
STR_WIDTH = 4960
STR_HEIGHT = 3488

# ── 원본 이미지 ↔ STR 마스크 매핑 ──
IMAGE_MAP = {
    "APT_FP_OCR_013577684": {"original": "APT_FP_OCR_013577684.PNG", "str_mask": "APT_FP_OCR_013577684_STR_Result.png"},
    "APT_FP_SPA_004998964": {"original": "APT_FP_SPA_004998964.PNG", "str_mask": "APT_FP_SPA_004998964_STR_Result.png"},
    "digeut_plan_floor1":   {"original": "digeut_plan_floor1.jpg",   "str_mask": "digeut_plan_floor1_STR_Result.png"},
    "digeut_plan_floor2":   {"original": "digeut_plan_floor2.jpg",   "str_mask": "digeut_plan_floor2_STR_Result.png"},
    "NamSan_1F":            {"original": "NamSan_1F.jpg",            "str_mask": "NamSan_1F_STR_Result.png"},
    "system_plan":          {"original": "system_plan.png",          "str_mask": "system_plan_STR_Result.png"},
    "test_1F":              {"original": "test_1F.png",              "str_mask": "test_1F_STR_Result.png"},
    "toilet_plan_floor1":   {"original": "toilet_plan_floor1.png",   "str_mask": "toilet_plan_floor1_STR_Result.png"},
}


# ================================================================
# Model Loading & Inference
# ================================================================

def load_model(checkpoint_path, num_classes=3, backbone='resnet101', device='cuda'):
    """boundary_best.pth 모델 로드"""
    model = DeepLabV3PlusMT(
        num_classes=num_classes,
        backbone=backbone,
        pretrained_backbone=False,
        enable_edge_head=True,
        enable_dist_head=True,
    ).to(device)

    state = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if 'model' in state:
        state = state['model']
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def preprocess(image_path, max_size=2048):
    """이미지 로드 + ImageNet 정규화"""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"이미지 로드 실패: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]
    scale = 1.0
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)

    tensor = image.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    tensor = (tensor - mean) / std
    tensor = torch.tensor(tensor.transpose(2, 0, 1)).unsqueeze(0).float()

    return image, tensor, scale


@torch.no_grad()
def predict(model, tensor, device):
    """모델 추론 → seg/edge/dist 출력"""
    tensor = tensor.to(device)
    outputs = model(tensor)

    seg = outputs['seg'].softmax(dim=1)
    result = {
        'seg_prob': seg.cpu().numpy()[0],
        'seg_label': seg.argmax(dim=1).cpu().numpy()[0],
    }

    if 'edge' in outputs:
        result['edge'] = outputs['edge'].cpu().numpy()[0, 0]
    if 'dist' in outputs:
        result['dist'] = outputs['dist'].cpu().numpy()[0, 0]

    return result


# ================================================================
# Post-Processing
# ================================================================

def postprocess_wall_mask(seg_label, edge_pred=None, dist_pred=None,
                          ero_radius=2, min_area=200):
    """
    벽체 마스크 후처리.
    Edge/Distance head 출력을 활용하여 경계 보정.
    """
    wall_mask = (seg_label == 1).astype(np.uint8) * 255

    # Edge-guided boundary refinement
    edge_used = False
    if edge_pred is not None and (edge_pred.max() - edge_pred.min()) > 0.2:
        edge_binary = (edge_pred > 0.5).astype(np.uint8) * 255
        edge_dilated = cv2.dilate(edge_binary, np.ones((3, 3), np.uint8))
        wall_near_edge = cv2.bitwise_and(wall_mask, edge_dilated)
        wall_mask = cv2.bitwise_or(wall_mask, wall_near_edge)
        edge_used = True

    # Distance-guided thresholding
    dist_used = False
    if dist_pred is not None and (dist_pred.max() - dist_pred.min()) > 0.3:
        dist_wall = (dist_pred > 0.05).astype(np.uint8) * 255
        wall_mask = cv2.bitwise_and(wall_mask, dist_wall)
        dist_used = True

    # Morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (ero_radius * 2 + 1, ero_radius * 2 + 1))
    wall_mask = cv2.erode(wall_mask, k)
    wall_mask = cv2.dilate(wall_mask, k)

    # Smooth boundaries
    wall_mask = cv2.GaussianBlur(wall_mask.astype(np.float32), (7, 7), 2.0)
    wall_mask = (wall_mask > 127).astype(np.uint8) * 255

    # Remove small components
    lab = label(wall_mask > 0)
    wall_mask = (remove_small_objects(lab, min_size=min_area) > 0).astype(np.uint8) * 255

    return wall_mask, edge_used, dist_used


def upscale_mask(mask, target_w, target_h):
    """마스크를 타겟 해상도로 업스케일"""
    if mask.shape[1] == target_w and mask.shape[0] == target_h:
        return mask
    resized = cv2.resize(mask, (target_w, target_h),
                         interpolation=cv2.INTER_NEAREST)
    return resized


# ================================================================
# Comparison & Visualization
# ================================================================

def compare_masks(boundary_mask, str_mask):
    """두 마스크의 유사도 비교"""
    b = (boundary_mask > 127).astype(bool)
    s = (str_mask > 127).astype(bool)

    intersection = np.sum(b & s)
    union = np.sum(b | s)
    iou = intersection / union if union > 0 else 0.0

    boundary_px = np.sum(b)
    str_px = np.sum(s)
    overlap_pct = intersection / str_px * 100 if str_px > 0 else 0.0

    return {
        "boundary_wall_px": int(boundary_px),
        "str_wall_px": int(str_px),
        "intersection_px": int(intersection),
        "union_px": int(union),
        "iou": round(iou, 4),
        "overlap_with_str_pct": round(overlap_pct, 1),
        "boundary_only_px": int(np.sum(b & ~s)),
        "str_only_px": int(np.sum(~b & s)),
    }


def create_comparison_image(boundary_mask, str_mask, image_name):
    """비교 시각화 생성 (빨강=boundary만, 초록=공통, 파랑=STR만)"""
    b = (boundary_mask > 127)
    s = (str_mask > 127)

    h, w = boundary_mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[b & s] = [0, 255, 0]      # 초록: 공통
    vis[b & ~s] = [0, 0, 255]     # 빨강: boundary만 (BGR)
    vis[~b & s] = [255, 0, 0]     # 파랑: STR만 (BGR)

    # 범례 추가
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(vis, f"{image_name}", (20, 40), font, 1.0, (255, 255, 255), 2)
    cv2.putText(vis, "Green=Both  Red=Boundary-only  Blue=STR-only",
                (20, 80), font, 0.7, (200, 200, 200), 1)

    return vis


def fuse_masks(boundary_mask, str_mask, mode="union"):
    """
    두 마스크를 융합.

    mode:
      - "union":        합집합 (OR). 두 모델의 장점 결합.
      - "intersection":  교집합 (AND). 둘 다 동의한 부분만.
      - "boundary":     boundary 모델만 사용.
      - "str":          STR 모델만 사용.
    """
    b = (boundary_mask > 127).astype(np.uint8)
    s = (str_mask > 127).astype(np.uint8)

    if mode == "union":
        fused = cv2.bitwise_or(b * 255, s * 255)
    elif mode == "intersection":
        fused = cv2.bitwise_and(b * 255, s * 255)
    elif mode == "boundary":
        fused = b * 255
    elif mode == "str":
        fused = s * 255
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")

    return fused


def cleanup_fused_mask(fused_mask, min_area=300):
    """융합 마스크의 노이즈 제거 + 형태학적 정리"""
    # 작은 갭 메우기
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    fused_mask = cv2.morphologyEx(fused_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 작은 파편 제거
    lab = label(fused_mask > 0)
    fused_mask = (remove_small_objects(lab, min_size=min_area) > 0).astype(np.uint8) * 255

    return fused_mask


# ================================================================
# Run Management
# ================================================================

def get_next_run_number(runs_dir):
    """다음 run 번호 반환"""
    runs_dir.mkdir(parents=True, exist_ok=True)
    existing = [d.name for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not existing:
        return 1
    nums = []
    for name in existing:
        try:
            nums.append(int(name.split("_")[1]))
        except (IndexError, ValueError):
            pass
    return max(nums, default=0) + 1


# ================================================================
# Main
# ================================================================

def process_image(model, image_key, info, output_dir, device, args):
    """단일 이미지 처리"""
    original_path = ORIGINAL_IMAGES_DIR / info["original"]
    str_mask_path = STR_MASKS_DIR / info["str_mask"]

    if not original_path.exists():
        print(f"  [SKIP] 원본 이미지 없음: {original_path}")
        return None

    t0 = time.time()

    # 1. 모델 추론
    image_rgb, tensor, scale = preprocess(str(original_path), args.max_size)
    model_h, model_w = image_rgb.shape[:2]
    result = predict(model, tensor, device)

    # 2. 후처리
    wall_mask, edge_used, dist_used = postprocess_wall_mask(
        result['seg_label'],
        result.get('edge'),
        result.get('dist'),
        ero_radius=args.ero_radius,
        min_area=args.min_area,
    )

    wall_px_model = int(np.sum(wall_mask > 0))

    # 3. STR 해상도로 업스케일 (4960x3488)
    wall_mask_full = upscale_mask(wall_mask, STR_WIDTH, STR_HEIGHT)
    wall_px_full = int(np.sum(wall_mask_full > 0))

    # 4. 출력 저장
    img_dir = output_dir / (image_key + "_STR_Result")
    img_dir.mkdir(parents=True, exist_ok=True)

    # 벽체 마스크 (STR 호환 해상도)
    cv2.imwrite(str(img_dir / "wall_mask_boundary.png"), wall_mask_full)

    # 모델 해상도 출력물
    cv2.imwrite(str(img_dir / "wall_mask_model_res.png"), wall_mask)

    # Edge 예측
    if 'edge' in result:
        edge_vis = (result['edge'] * 255).astype(np.uint8)
        cv2.imwrite(str(img_dir / "edge_prediction.png"), edge_vis)

    # Distance 예측
    if 'dist' in result:
        dist_vis = ((result['dist'] + 1) / 2 * 255).astype(np.uint8)
        cv2.imwrite(str(img_dir / "distance_prediction.png"), dist_vis)

    # Segmentation 시각화
    colors = {0: [0, 0, 0], 1: [0, 255, 0], 2: [0, 0, 255]}
    seg_vis = np.zeros((model_h, model_w, 3), dtype=np.uint8)
    for cls_id, color in colors.items():
        seg_vis[result['seg_label'] == cls_id] = color
    cv2.imwrite(str(img_dir / "segmentation.png"), seg_vis)

    # 5. STR 마스크와 비교 + Fusion
    comparison = None
    fusion_stats = None
    str_mask = None

    if str_mask_path.exists():
        str_mask = cv2.imread(str(str_mask_path), cv2.IMREAD_GRAYSCALE)
        if str_mask is not None:
            comparison = compare_masks(wall_mask_full, str_mask)

            # 비교 시각화
            comp_img = create_comparison_image(wall_mask_full, str_mask, image_key)
            comp_small = cv2.resize(comp_img, (STR_WIDTH // 2, STR_HEIGHT // 2))
            cv2.imwrite(str(img_dir / "comparison_boundary_vs_str.png"), comp_small)

            # 6. Fusion 마스크 생성
            fusion_mode = args.fusion
            fused = fuse_masks(wall_mask_full, str_mask, mode=fusion_mode)
            fused = cleanup_fused_mask(fused, min_area=args.min_area)
            fused_px = int(np.sum(fused > 0))

            # 저장: run 폴더
            cv2.imwrite(str(img_dir / f"wall_mask_fused_{fusion_mode}.png"), fused)

            # 저장: 파이프라인 입력 폴더 (contour_preprocess/input_wall_fused/)
            FUSED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            fused_filename = info["str_mask"]  # STR 마스크와 동일한 파일명
            cv2.imwrite(str(FUSED_OUTPUT_DIR / fused_filename), fused)

            fusion_stats = {
                "mode": fusion_mode,
                "fused_wall_px": fused_px,
                "fused_coverage_pct": round(fused_px / (STR_WIDTH * STR_HEIGHT) * 100, 2),
                "boundary_px": int(np.sum(wall_mask_full > 0)),
                "str_px": int(np.sum(str_mask > 127)),
            }

    elapsed = time.time() - t0

    # 7. 리포트
    report = {
        "image_key": image_key,
        "original_path": str(original_path),
        "original_size": f"{image_rgb.shape[1]}x{image_rgb.shape[0]}",
        "model_input_size": f"{model_w}x{model_h}",
        "output_size": f"{STR_WIDTH}x{STR_HEIGHT}",
        "wall_pixels_model_res": wall_px_model,
        "wall_pixels_full_res": wall_px_full,
        "wall_coverage_pct": round(wall_px_full / (STR_WIDTH * STR_HEIGHT) * 100, 2),
        "edge_head_used": edge_used,
        "dist_head_used": dist_used,
        "classes_detected": [int(c) for c in np.unique(result['seg_label'])],
        "processing_time_sec": round(elapsed, 2),
    }
    if comparison:
        report["comparison_vs_str"] = comparison
    if fusion_stats:
        report["fusion"] = fusion_stats

    with open(img_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Boundary Model Inference for GB1 Pipeline")
    parser.add_argument("--image", type=str, default=None,
                        help="특정 이미지 키만 처리 (예: digeut_plan_floor1)")
    parser.add_argument("--tag", type=str, default="",
                        help="Run 태그")
    parser.add_argument("--max-size", type=int, default=2048,
                        help="모델 입력 최대 해상도 (default: 2048)")
    parser.add_argument("--ero-radius", type=int, default=2,
                        help="형태학적 처리 반경 (default: 2)")
    parser.add_argument("--min-area", type=int, default=200,
                        help="최소 컴포넌트 면적 (default: 200)")
    parser.add_argument("--num-classes", type=int, default=3,
                        help="모델 클래스 수 (default: 3)")
    parser.add_argument("--backbone", type=str, default="resnet101",
                        help="모델 backbone (default: resnet101)")
    parser.add_argument("--fusion", type=str, default="union",
                        choices=["union", "intersection", "boundary", "str"],
                        help="Fusion 모드 (default: union)")
    args = parser.parse_args()

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Model load
    print(f"Loading model: {CHECKPOINT_PATH.name}")
    model = load_model(CHECKPOINT_PATH, args.num_classes, args.backbone, device)
    print(f"  Model loaded successfully")

    # Run directory
    run_num = get_next_run_number(RUNS_DIR)
    tag_str = f"_{args.tag}" if args.tag else ""
    run_name = f"run_{run_num:03d}{tag_str}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nRun: {run_name}")
    print(f"Output: {run_dir}")

    # 이미지 선택
    if args.image:
        if args.image in IMAGE_MAP:
            images = {args.image: IMAGE_MAP[args.image]}
        else:
            # 부분 매칭
            matches = {k: v for k, v in IMAGE_MAP.items() if args.image in k}
            if not matches:
                print(f"이미지를 찾을 수 없습니다: {args.image}")
                print(f"사용 가능: {list(IMAGE_MAP.keys())}")
                return
            images = matches
    else:
        images = IMAGE_MAP

    # Config 저장
    config = {
        "checkpoint": str(CHECKPOINT_PATH),
        "max_size": args.max_size,
        "ero_radius": args.ero_radius,
        "min_area": args.min_area,
        "num_classes": args.num_classes,
        "backbone": args.backbone,
        "fusion_mode": args.fusion,
        "device": str(device),
        "images": list(images.keys()),
        "created_at": datetime.now().isoformat(),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 처리
    print(f"\n{'='*70}")
    print(f"  Boundary Model Inference - {len(images)} images")
    print(f"{'='*70}")

    results = []
    for image_key, info in images.items():
        print(f"\n[{image_key}]")
        report = process_image(model, image_key, info, run_dir, device, args)
        if report:
            wall_px = report["wall_pixels_full_res"]
            coverage = report["wall_coverage_pct"]
            print(f"  Model res: {report['model_input_size']}")
            print(f"  Wall px: {wall_px:,} ({coverage}%)")
            print(f"  Edge head: {'active' if report['edge_head_used'] else 'skipped'}")
            print(f"  Dist head: {'active' if report['dist_head_used'] else 'skipped'}")

            comp = report.get("comparison_vs_str")
            if comp:
                print(f"  vs STR: IoU={comp['iou']:.3f}, "
                      f"Boundary-only={comp['boundary_only_px']:,}px, "
                      f"STR-only={comp['str_only_px']:,}px")

            fusion = report.get("fusion")
            if fusion:
                print(f"  Fused ({fusion['mode']}): {fusion['fused_wall_px']:,}px "
                      f"({fusion['fused_coverage_pct']}%)")

            results.append(report)
        else:
            results.append({"image_key": image_key, "status": "skipped"})

    # 요약 테이블
    print(f"\n{'='*70}")
    print(f"  Summary")
    print(f"{'='*70}")
    print(f"{'Image':<30s} {'Boundary':>10s} {'STR':>10s} {'Fused':>10s} {'IoU':>6s}")
    print(f"{'-'*30} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")

    for r in results:
        if r.get("status") == "skipped":
            print(f"{r['image_key']:<30s} {'SKIP':>10s}")
            continue

        name = r["image_key"][:30]
        bpx = f"{r['wall_pixels_full_res']:,}"

        comp = r.get("comparison_vs_str", {})
        iou = f"{comp.get('iou', 0):.3f}" if comp else "N/A"
        spx = f"{comp.get('str_wall_px', 0):,}" if comp else "N/A"

        fusion = r.get("fusion", {})
        fpx = f"{fusion.get('fused_wall_px', 0):,}" if fusion else "N/A"

        print(f"{name:<30s} {bpx:>10s} {spx:>10s} {fpx:>10s} {iou:>6s}")

    print(f"\nFused masks saved to: {FUSED_OUTPUT_DIR}")

    # 전체 결과 저장
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {run_dir}")


if __name__ == "__main__":
    main()
