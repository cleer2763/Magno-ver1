# line_vectorize/CLAUDE.md (GB1 개선 버전)

## Overview

스켈레톤 직선화 및 좌표 추출 파이프라인. `contour_preprocess/`의 최종 스켈레톤을 입력받아, 지그재그 픽셀을 깨끗한 직선 선분으로 변환하고 각 선분의 (x1,y1,x2,y2) 픽셀 좌표를 추출한다.

DH1 대비 LSD 하이브리드 모드, T-교차점 연장, 끝점 스냅 등을 추가한 개선 버전.

## Pipeline

```
step6_junction_refine.png (또는 step5 폴백)
        │
  Stage 0: 그래프 추출 (조정 가능한 클러스터 반경)
        │
  Stage 1: DP + LSD 하이브리드 단순화
        │  DP: 그래프 기반 + LSD: 직접 라인 검출 → 합성
        ▼
  Stage 2: 라인 정규화 (확장)
        │  [2-1] H/V 스냅
        │  [2-2] 교차점 대각선 제거
        │  [2-3] 공선 병합
        │  [2-4] 미세 선분 제거
        │  [2-5] T-교차점 연장 (신규)
        │  [2-6] 끝점 스냅 (신규)
        ▼
  Stage 3: 내보내기
        │  line_segments.json + 시각화 PNG 4장
        ▼
  line_vectorize/runs/run_XXX/
```

## Parameters

| 파라미터 | 기본값 | DH1 대비 | 설명 |
|---------|--------|---------|------|
| `JUNCTION_CLUSTER_RADIUS` | 2 | **신규** | 교차점 dilation 반경 (조정 가능) |
| `DP_EPSILON` | 2.0 | 동일 | Douglas-Peucker 허용 편차 (px) |
| `USE_LSD_HYBRID` | True | **신규** | LSD 하이브리드 모드 사용 여부 |
| `LSD_MIN_LENGTH` | 30.0 | **신규** | LSD에서 채택할 최소 선분 길이 (px) |
| `HV_SNAP_ANGLE_DEG` | 3.0 | 동일 | H/V 스냅 각도 임계값 (도) |
| `COLLINEAR_DIST_TOL` | 2.0 | 동일 | 공선 병합: 수직 거리 허용치 (px) |
| `COLLINEAR_GAP_TOL` | 15.0 | 동일 | 공선 병합: 갭 허용치 (px) |
| `MIN_SEGMENT_LENGTH` | 5.0 | 동일 | 최소 선분 길이 (px) |
| `JUNCTION_DIAG_MAX_LENGTH` | 15.0 | 동일 | 교차점 대각선 제거 임계값 (px) |
| `T_JUNCTION_GAP_TOL` | 10.0 | **신규** | T-교차점 갭 허용치 (px) |
| `ENDPOINT_SNAP_DIST` | 5.0 | **신규** | 끝점 스냅 거리 (px) |
| `SOURCE_RUN` | "latest" | 동일 | contour_preprocess 소스 run |

## Usage

```bash
python line_vectorize/skeleton_vectorize.py
python line_vectorize/skeleton_vectorize.py --tag "gb1_test" --source-run latest
```

## Output

각 이미지별 출력:
- `step0_graph.png` — 그래프 노드+에지 (교차점=빨강, 끝점=초록)
- `step1_simplified.png` — DP+LSD 합성 결과 (다색 선분, 흰색 꼭짓점)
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
  "pipeline_version": "GB1",
  "line_segments": [
    {"id": "seg_001", "x1": 1250, "y1": 800, "x2": 2100, "y2": 800,
     "length_px": 850.0, "angle_deg": 0.0, "orientation": "H"}
  ]
}
```

## DH1 대비 개선 효과

| 개선 항목 | 기대 효과 |
|----------|----------|
| LSD 하이브리드 | 긴 직선 벽의 정확도 향상 (DP의 지그재그 보완) |
| T-교차점 연장 | 벽 교차점에서 미세 갭 해결 |
| 끝점 스냅 | 같은 점에서 만나는 선분들의 좌표 정합 |
| 조정 가능 클러스터 반경 | 다양한 교차점 크기에 대응 |

## Key Implementation Details

- **LSD 하이브리드**: LSD가 검출한 긴 선분이 DP의 짧은 선분들을 "커버"하면 LSD 선분으로 대체
- **T-교차점 연장**: H선분 끝점이 V선분에 gap_tol 이내이면 V선분까지 연장 (역방향도 동일)
- **끝점 스냅**: 모든 끝점을 greedy 클러스터링하여 근접 끝점을 중심점으로 통합
- **스켈레톤 폴백**: step6 → step5_topo → step5_centerline 순서로 자동 탐색
