# contour_preprocess — Wall Centerline Extraction (GB1 개선 버전)

Binary wall segmentation mask를 1px 중심선 스켈레톤으로 변환하는 모듈.
DH1 파이프라인(6단계)을 7단계로 확장하고 각 단계 알고리즘을 개선한 버전.

## 7-Stage Pipeline (wall_centerline.py)

| Stage | 이름 | DH1 대비 변경 |
|-------|------|--------------|
| 0 | 적응적 소형 연결 요소 제거 | **개선**: 고정 면적 → 비율 기반 적응적 임계값 |
| 1 | 거리 변환 필터 | 동일 |
| 2 | 모폴로지 닫힘 + 열림 | **개선**: 닫힘만 → 닫힘+열림 (인접 벽 분리) |
| 3 | 컨투어 계층 기반 공극 채우기 | **개선**: 역상 연결 요소 → `RETR_CCOMP` 기반 |
| 4 | Zhang-Suen 골격화 | 동일 |
| 5 | 토폴로지 인식 가지치기 | **개선**: 단순 끝점 제거 → BFS 분기점 거리 기반 |
| 6 | 교차점 정리 | **신규**: T/L 교차점 주변 재스켈레톤화 |

### Tunable Parameters

`wall_centerline.py` 상단 `★★★ 사용자 설정 영역 ★★★` 에서 조정:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MIN_COMPONENT_RATIO` | 0.001 | 전체 흰색 면적 대비 최소 비율 |
| `MIN_COMPONENT_AREA_FLOOR` | 200 | 적응적 임계값의 최소 하한 (px) |
| `MIN_WALL_HALF_THICKNESS` | 3 | 거리 변환 임계값 (노이즈 제거) |
| `CLOSING_KERNEL_SIZE` | 5 | 모폴로지 닫힘 커널 크기 |
| `OPENING_KERNEL_SIZE` | 3 | 모폴로지 열림 커널 크기 (0=비활성화) |
| `MAX_VOID_AREA` | 200 | 채울 최대 구멍 면적 (px) |
| `MAX_SPUR_LENGTH` | 20 | 제거할 최대 가지 길이 (px) |
| `JUNCTION_REFINE_RADIUS` | 3 | 교차점 정리 반경 (px) |

### Running

```bash
python contour_preprocess/wall_centerline.py
python contour_preprocess/wall_centerline.py --tag "gb1_baseline"
```

- Input: `input_wall/*.png` (binary: white=wall, black=background)
- Output: `runs/run_NNN_<params>/` (auto-numbered, 이전 run 보존)

### Run Folder Structure

```
runs/run_001_gb1_baseline_R0.001_T3_C5_O3_V200_S20_J3/
├── config.json
└── <image_name>/
    ├── input.png
    ├── step0_component_filter.png
    ├── step1_dist_noise_removal.png
    ├── step2_morpho_close_open.png
    ├── step3_void_fill.png
    ├── step4_skeleton.png
    ├── step5_topo_prune.png
    └── step6_junction_refine.png  ← 최종 출력
```

## Output Specification

최종 출력 `step6_junction_refine.png`은 다음을 보장:

1. **완벽한 이진**: 픽셀값 0 또는 255만 존재
2. **1px 폭**: 벽체 중심선이 정확히 1px 너비 (교차점 포함)
3. **검정 배경(0) 위 흰색 선(255)**

## DH1 대비 개선 효과

| 개선 항목 | 기대 효과 |
|----------|----------|
| 적응적 면적 필터 | 이미지 해상도별 자동 최적화 |
| 닫힘+열림 2단계 | 인접 벽 합쳐짐 방지 |
| 컨투어 계층 공극 | 중첩 구멍 정확 감지 |
| 토폴로지 가지치기 | 중요한 벽 끝 보존, 노이즈만 제거 |
| 교차점 정리 | T/L 교차점 2-3px 아티팩트 해결 |

## Dependencies

```
opencv-contrib-python>=4.8.0  # cv2.ximgproc.thinning (Zhang-Suen)
numpy>=1.24.0
```

Fallback: `cv2.ximgproc` 미사용 시 `skimage.morphology.skeletonize` 자동 전환.
