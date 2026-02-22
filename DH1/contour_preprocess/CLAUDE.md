# contour_preprocess — Wall Centerline Extraction

Binary wall segmentation mask를 1px 중심선 스켈레톤으로 변환하는 모듈.

## 6-Stage Pipeline (wall_centerline.py)

STR 모델 출력(흰색 벽체, 검정 배경)을 6단계 처리:

| Stage | 이름 | 설명 |
|-------|------|------|
| 0 | 소형 연결 요소 제거 | 면적 기반 노이즈 blob 필터링 |
| 1 | 거리 변환 필터 | 얇은 노이즈 제거, 벽 두께 복원 |
| 2 | 모폴로지 닫힘 | 벽체 틈 연결 (두께 증가 없이) |
| 3 | 공극 채우기 | 벽 내부 작은 구멍 채움, 방은 유지 |
| 4 | Zhang-Suen 골격화 | 1px 중심선 추출 + 이진화 보장 |
| 5 | 잔가지 가지치기 | 짧은 branch artifact 반복 제거 + 최종 이진화 |

### Tunable Parameters

`wall_centerline.py` 상단 `★★★ 사용자 설정 영역 ★★★` 에서 조정:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MIN_COMPONENT_AREA` | 500 | 유지할 최소 연결 요소 면적 (px) |
| `MIN_WALL_HALF_THICKNESS` | 3 | 거리 변환 임계값 (노이즈 제거) |
| `CLOSING_KERNEL_SIZE` | 5 | 모폴로지 닫힘 커널 크기 |
| `MAX_VOID_AREA` | 200 | 채울 최대 구멍 면적 (px) |
| `PRUNING_LENGTH` | 10 | iteration당 제거할 끝점 픽셀 수 |
| `PRUNING_ITERATIONS` | 3 | 가지치기 반복 횟수 |

### Running

```bash
python contour_preprocess/wall_centerline.py
python contour_preprocess/wall_centerline.py --tag "baseline"
```

- Input: `input_wall/*.png` (binary: white=wall, black=background)
- Output: `runs/run_NNN_<params>/` (auto-numbered, 이전 run 보존)

### Run Folder Structure

```
runs/run_001_A500_T3_C5_V200_P10x3/
├── config.json              # 파라미터 + 통계 + 타이밍
└── <image_name>/
    ├── input.png
    ├── step0_component_filter.png
    ├── step1_dist_noise_removal.png
    ├── step2_morpho_closing.png
    ├── step3_void_fill.png
    ├── step4_skeleton.png
    └── step5_centerline.png   ← 최종 출력 (0/255 이진, 1px 폭)
```

## Output Specification

최종 출력 `step5_centerline.png`은 다음을 보장:

1. **완벽한 이진**: 픽셀값 0 또는 255만 존재 (중간값 없음)
2. **1px 폭**: 벽체 중심선이 정확히 1px 너비
3. **검정 배경(0) 위 흰색 선(255)**

이 조건은 `cv2.HoughLinesP`, `cv2.createLineSegmentDetector` 등 OpenCV 라인 검출 함수의 입력 요건을 만족한다.

## Known Characteristics (다음 단계 참고)

현재 스켈레톤 품질 평가 (8장 테스트 기준):

| 항목 | 상태 | 비고 |
|------|------|------|
| 1px 폭 | 양호 | 95%+ 픽셀이 정확히 1px |
| 이진값(0/255) | 보장됨 | Stage 4, 5 후 `cv2.threshold` 적용 |
| 노이즈 | 양호 | Stage 0-3에서 효과적 제거 |
| 가지치기 | 양호 | 14-21% 스퍼 제거 |
| T/L 교차점 | 주의 | 2-3px 넓은 영역 존재 — 라인 검출 시 후처리 필요 |
| 대각선 벽체 | 주의 | 래스터 계단 패턴 — 라인 병합 후처리 필요 |

## Dependencies

```
opencv-contrib-python>=4.8.0  # cv2.ximgproc.thinning (Zhang-Suen)
numpy>=1.24.0
```

Fallback: `cv2.ximgproc` 미사용 시 `skimage.morphology.skeletonize` 자동 전환.
