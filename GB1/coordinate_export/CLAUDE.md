# coordinate_export/CLAUDE.md (GB1 Stage 3+4, 10단계 최적화 파이프라인)

## Overview

픽셀 좌표 선분을 mm 좌표로 변환하고 최적화하는 모듈.
`line_vectorize/`의 `line_segments.json`을 입력받아,
10단계 파이프라인으로 처리하며 각 단계별 중간 결과를 JSON으로 저장한다.

변환(Step 0-3) + 최적화(Step 4-7) + 검증(Step 8-9) + 시각화 + 내보내기(Step 10) 구조.

### Calibration 모드 (3가지)

| 모드 | CLI | 설명 |
|------|-----|------|
| **MAP** (권장) | `--calibration-map calibration_map.json` | 수동+자동 혼합. 등록 이미지는 수동 calibration, 미등록은 자동 |
| **AUTO** | (인자 없음) | 전체 이미지 자동 캘리브레이션 (bbox 기반) |
| **SINGLE** | `--calibration digeut_1F.json` | 단일 calibration 전체 적용 (기존 호환) |

### Auto-Calibration 알고리즘

수동 calibration이 없는 이미지에 자동 적용:
1. **바운딩 박스 검출**: 모든 선분 끝점의 bbox 계산
2. **Origin 설정**: bbox 좌하단 (image: x_min, y_max)
3. **Scale 적용**: 기본 8.6 mm/px (`--default-scale`로 조정 가능)
4. **구조 치수 산출**: bbox_extent × scale
5. **그리드 자동 감지**: H선분 y좌표 / V선분 x좌표 1D 클러스터링 (tol=200mm)
6. **Boundary 추가**: 그리드에 0과 최대값 경계 추가

## 10-Step Pipeline (pixel_to_master.py)

| Step | 이름 | 알고리즘 | 출력 |
|------|------|---------|------|
| 0 | Calibration 로드/생성 | 수동 JSON 파싱 또는 자동 bbox 기반 생성 | `step0_calibration.json` |
| 1 | 원본 선분 통계 분석 | 방향별 분류(H/V/D) + 길이 분포 + 공간 바운딩 박스 | `step1_raw_stats.json` |
| 2 | 픽셀 -> mm 변환 (Raw) | 선형 변환 + Y축 반전: `mm = (px - origin) * scale` | `step2_mm_raw.json` |
| 3 | mm 좌표 반올림 | 양자화(Quantization): `round(mm / unit) * unit` | `step3_mm_rounded.json` |
| **4** | **중복 선분 제거** | **Canonical Key Hashing (방향 정규화 + 허용 오차 양자화)** | `step4_deduplicated.json` |
| **5** | **대각선 아티팩트 필터** | **2단계: 짧은 대각선 제거(<300mm) + 거의-H/V 스냅(20°)** | `step5_diagonal_filtered.json` |
| **6** | **공선 선분 병합** | **축 정렬 1D 오버랩 병합 (H/V 각각, axis_tol=20mm, gap=50mm)** | `step6_collinear_merged.json` |
| **7** | **구조 그리드 스냅** | **그리드 라인 근접 좌표 정렬 (수동 또는 자동 감지 그리드)** | `step7_grid_snapped.json` |
| 8 | 좌표 검증 + 이상치 탐지 | 최소 길이 필터(50mm) + 구조 치수 대비 마진 이상치 플래그 | `step8_validated.json` |
| 9 | 벽체 통계 분석 (mm) | mm 길이 분포 + 방향별 통계 + 히스토그램 | `step9_wall_stats.json` |
| viz | 시각화 | matplotlib 전후 비교 + 최종 이미지 | `viz_comparison.png`, `viz_final.png` |
| 10 | MagnoLevelData 내보내기 | MagnoLevelData v3.0 JSON 생성 | `magno_level_data.json` |

### Pipeline Flow

```
line_segments.json (px) + [calibration.json 또는 auto-calibrate]
        |
  Step 0: Calibration 로드/생성
        |  수동: JSON 파싱 + origin/scale 추출
        |  자동: bbox 검출 + 기본 scale + 그리드 감지
        v
  Step 1: 원본 선분 통계 (px 공간)
        v
  Step 2: px -> mm 변환 (Raw float)
        |  mm_x = (px_x - origin_x) * scale_x
        |  mm_y = (origin_y - px_y) * scale_y [Y축 반전]
        v
  Step 3: mm 반올림/양자화
        v
  Step 4: 중복 선분 제거
        |  Canonical Key Hashing (tol=2mm)
        v
  Step 5: 대각선 아티팩트 필터
        |  Stage A: 짧은 대각선 제거 (<300mm)
        |  Stage B: 거의-H/V 스냅 (20도 이내)
        v
  Step 6: 공선 선분 병합
        |  H: y좌표 그룹핑(20mm) -> x구간 병합(gap 50mm)
        |  V: x좌표 그룹핑(20mm) -> y구간 병합(gap 50mm)
        v
  Step 7: 구조 그리드 스냅
        |  그리드 라인 기준 100mm 이내 스냅
        v
  Step 8: 좌표 검증 + 이상치
        |  최소 길이 50mm 필터 + 마진(500mm) 밖 = 이상치
        v
  Step 9: 벽체 통계 (mm 공간)
        v
  Visualization: 전후 비교 PNG
        v
  Step 10: MagnoLevelData v3.0 JSON
        v
  coordinate_export/runs/run_XXX/이미지명/
```

## Parameters

### CLI 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| `--calibration-map` | (없음) | calibration_map.json 경로 (MAP 모드, 권장) |
| `--calibration` | (없음) | calibration.json 경로 (SINGLE 모드) |
| `--default-scale` | `8.6` | 자동 캘리브레이션 기본 스케일 (mm/px) |
| `--source-run` | `latest` | line_vectorize run 폴더 |
| `--image` | (전체) | 특정 이미지만 처리 |
| `--tag` | `""` | run 태그 |
| `--level` | `1F` | 층 이름 |
| `--wall-height` | `2400` | 벽 높이 (mm) |
| `--wall-thickness` | `200` | 벽 두께 (mm) |
| `--round-to` | `1` | mm 반올림 단위 (1=정수, 10=10mm단위) |

### 내부 상수 (최적화 파라미터)

| 상수 | 기본값 | Step | 설명 |
|------|--------|------|------|
| `OUTLIER_MARGIN_MM` | `500` | 8 | 이상치 판정 마진 (mm) |
| `DEDUP_TOL_MM` | `2` | 4 | 중복 판정 허용 오차 (mm) |
| `DIAG_MIN_LENGTH_MM` | `300` | 5 | 짧은 대각선 최소 길이 (mm) |
| `DIAG_SNAP_ANGLE_DEG` | `20` | 5 | 거의-H/V 스냅 각도 (도) |
| `COLLINEAR_AXIS_TOL_MM` | `20` | 6 | 공선 축 허용 오차 (mm) |
| `COLLINEAR_GAP_TOL_MM` | `50` | 6 | 공선 갭 허용 오차 (mm) |
| `GRID_SNAP_TOL_MM` | `100` | 7 | 그리드 스냅 거리 (mm) |
| `MIN_WALL_LENGTH_MM` | `50` | 8 | 최소 벽체 길이 필터 (mm) |
| `DEFAULT_SCALE_MM_PER_PX` | `8.6` | auto | 자동 캘리브레이션 기본 스케일 |
| `AUTO_GRID_CLUSTER_TOL_MM` | `200` | auto | 그리드 클러스터링 허용 오차 |

## Usage

```bash
# 권장: MAP 모드 (수동+자동 혼합)
python coordinate_export/pixel_to_master.py \
    --calibration-map calibration/calibration_map.json \
    --tag "map_v1"

# 전체 자동 캘리브레이션
python coordinate_export/pixel_to_master.py \
    --tag "auto_all"

# 자동 + 커스텀 스케일
python coordinate_export/pixel_to_master.py \
    --default-scale 9.0 --tag "auto_scale9"

# 기존 호환: 단일 캘리브레이션
python coordinate_export/pixel_to_master.py \
    --calibration calibration/digeut_1F_calibration.json \
    --tag "single"

# 특정 이미지만
python coordinate_export/pixel_to_master.py \
    --calibration-map calibration/calibration_map.json \
    --image digeut_plan_floor1_STR_Result \
    --tag "test"
```

## Calibration Data

### calibration/ 폴더 구조

```
calibration/
├── calibration_map.json              # 이미지별 매핑 설정
├── digeut_1F_calibration.json        # digeut 건물 수동 캘리브레이션
└── (향후 추가 건물별 calibration.json)
```

### calibration_map.json 형식

```json
{
  "description": "이미지별 캘리브레이션 매핑",
  "default_scale_mm_per_px": 8.6,
  "images": {
    "digeut_plan_floor1_STR_Result": {
      "calibration_file": "digeut_1F_calibration.json"
    }
  }
}
```

- `images`에 등록된 이미지: 지정된 calibration 파일 사용 (수동)
- 미등록 이미지: 자동 캘리브레이션 (bbox 기반 + default_scale)

### 수동 calibration 소스

contour 프로젝트에서 생성: `contour/output/{building}/{floor}/calibration.json`

## Output

### Run Folder Structure

```
runs/run_009_map_v1_L1F_H2400_T200_R1/
├── config.json
└── <이미지명>/
    ├── step0_calibration.json     # 수동 or 자동 캘리브레이션 정보
    ├── step1_raw_stats.json
    ├── step2_mm_raw.json
    ├── step3_mm_rounded.json
    ├── step4_deduplicated.json
    ├── step5_diagonal_filtered.json
    ├── step6_collinear_merged.json
    ├── step7_grid_snapped.json
    ├── step8_validated.json
    ├── step9_wall_stats.json
    ├── viz_comparison.png          # 전후 비교 시각화
    ├── viz_final.png               # 최종 결과 시각화
    └── magno_level_data.json       # MagnoLevelData v3.0
```

### MagnoLevelData v3.0 출력 형식

```json
{
  "metaData": {
    "fileType": "Magno_Level_Data",
    "version": "3.0"
  },
  "levelSettings": {
    "levelName": "1F",
    "levelHeight": 2400,
    "wallThickness": 200
  },
  "elements": {
    "walls": [
      {
        "id": "w_1f_001",
        "geometry": {
          "startPoint": {"x": 0.0, "y": 4900.0, "z": 0.0},
          "endPoint": {"x": 6000.0, "y": 4900.0, "z": 0.0}
        }
      }
    ],
    "doors": [],
    "floors": [],
    "verticalConnections": []
  }
}
```

## Dependencies

```
python>=3.8 (json, pathlib, argparse, math - 표준 라이브러리만 사용)
matplotlib (선택적 - 시각화용, pip install matplotlib)
```
