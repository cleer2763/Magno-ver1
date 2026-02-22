# line_vectorize/CLAUDE.md

## Overview

스켈레톤 직선화 및 좌표 추출 파이프라인. `contour_preprocess/`의 1px 스켈레톤(step5_centerline.png)을 입력받아, 지그재그 픽셀을 깨끗한 직선 선분으로 변환하고 각 선분의 (x1,y1,x2,y2) 픽셀 좌표를 추출한다.

## Pipeline

```
step5_centerline.png (1px 스켈레톤)
        │
  Stage 0: 그래프 추출
        │  픽셀 분류(끝점/체인/교차점) → 교차점 클러스터링(dilate) → 에지 추적
        ▼
  Stage 1: Douglas-Peucker 단순화
        │  각 에지의 픽셀 체인 → cv2.approxPolyDP → 직선 선분
        ▼
  Stage 2: 라인 정규화
        │  H/V 스냅 → 교차점 대각선 제거 → 공선 병합 → 미세 제거
        ▼
  Stage 3: 내보내기
        │  line_segments.json + 시각화 PNG 4장
        ▼
  line_vectorize/runs/run_XXX/
```

## Parameters

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| `DP_EPSILON` | 2.0 | Douglas-Peucker 허용 편차 (px) |
| `HV_SNAP_ANGLE_DEG` | 3.0 | H/V 스냅 각도 임계값 (도) |
| `COLLINEAR_DIST_TOL` | 2.0 | 공선 병합: 수직 거리 허용치 (px) |
| `COLLINEAR_GAP_TOL` | 15.0 | 공선 병합: 갭 허용치 (px) |
| `MIN_SEGMENT_LENGTH` | 5.0 | 최소 선분 길이 (px) |
| `JUNCTION_DIAG_MAX_LENGTH` | 15.0 | 교차점 대각선 제거 임계값 (px) |
| `SOURCE_RUN` | "latest" | contour_preprocess 소스 run |

## Usage

```bash
python line_vectorize/skeleton_vectorize.py
python line_vectorize/skeleton_vectorize.py --tag "test" --source-run latest
```

## Output

각 이미지별 출력:
- `step0_graph.png` — 그래프 노드+에지 (교차점=빨강, 끝점=초록)
- `step1_simplified.png` — DP 단순화 결과 (다색 선분, 흰색 꼭짓점)
- `step2_regularized.png` — 정규화 최종 (H=노랑, V=하늘, D=청록)
- `step3_overlay.png` — 최종 선분 + 스켈레톤 오버레이
- `line_segments.json` — 좌표 데이터

## line_segments.json Format

```json
{
  "image_name": "...",
  "image_size": {"width": 4960, "height": 3488},
  "num_segments": 89,
  "graph_stats": {"num_nodes": 37, "num_junctions": 31, "num_endpoints": 6, ...},
  "line_segments": [
    {"id": "seg_001", "x1": 1250, "y1": 800, "x2": 2100, "y2": 800,
     "length_px": 850.0, "angle_deg": 0.0, "orientation": "H"}
  ]
}
```

## Key Implementation Details

- **교차점 클러스터 팽창**: 3x3 dilate로 교차점 영역 확장, 짧은 계단 패턴 흡수
- **시작 노드 건너뜀**: 에지 추적 시 시작 노드 픽셀 재방문 방지
- **교차점 대각선 제거**: H/V 스냅 후, 15px 미만 D 선분을 교차점 아티팩트로 제거
- **공선 병합**: 같은 y(H) 또는 x(V) ±2px, 갭 ±15px 이내 선분 병합
