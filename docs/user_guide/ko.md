<div class="cover" markdown="1">

# sprayod 사용자 설명서

**분무 광학 깊이의 다중 산란 보정 (측정 OD → 참 OD)**

sprayod 0.1.0 · Windows 프로그램 `sprayod-gui.exe` · KAIST CNP² 연구실

</div>

<div class="toc-title">목차</div>

[TOC]

<div class="pagebreak"></div>

## 1. 이 프로그램이 하는 일과 필요한 이유

시선 방향 소광(extinction) 측정에서는 광원이 분무를 통과해 빛을 비추고, 카메라가 투과된 빛의 세기를 기록한다. 분무의 광학 깊이(optical depth, OD, τ)는 이 세기의 비로 구한다.

액적은 빛을 산란시킨다. 산란된 빛의 일부는 그래도 카메라에 들어온다. 그러면 카메라가 빛을 실제보다 많이 기록하고, **측정 OD는 참 OD보다 낮아진다**. 이것이 다중 산란 편향이다. 편향은 OD가 클수록 커진다. 밀도가 높은 분무에서는 측정 OD가 참 OD의 절반보다 작을 수도 있다.

sprayod는 이 편향을 제거한다. 화소마다 측정 OD를 참 OD로 변환한다. 변환은 실험 조건 세 가지에 따라 달라진다.

- 디퓨저 반각 (광원이 빛을 얼마나 넓게 퍼뜨리는지)
- 수집각 θc (카메라 렌즈가 빛을 얼마나 많이 모으는지)
- 액적 직경 d

변환 관계는 균일한 액적 매질에서의 빛 전달 몬테카를로 시뮬레이션으로 만들었다 (7장).

![측정 OD와 참 OD](img/00_measured_vs_true.png){: .fig-md}

<p class="caption">그림 1. 디퓨저 반각 0–30°에서 참 OD에 따른 측정 OD (시뮬레이션 데이터, f/5.0, d = 8.549 µm). 점선은 "편향 없음"이다. 디퓨저가 넓을수록 편향이 크다. sprayod는 이 곡선을 거꾸로 적용한다.</p>

## 2. 물리량

### 2.1 광학 깊이 τ

<div class="formula">τ = −ln(I/I0)</div>

- I는 분무가 있을 때의 세기, I0는 분무가 없을 때의 세기(기준 영상)이다.
- sprayod는 항상 **자연로그**를 쓴다. raw 영상에 dark 영상이 있으면 τ = −ln((I − dark)/(I0 − dark))이다.
- 일부 소프트웨어는 상용로그 "흡광도" A = −log10(I/I0)를 준다. 이때 **τ = A × ln 10 = 2.303 A**이다. GUI에서 올바른 밑을 선택해야 한다 (4.1절).

### 2.2 다중 산란

- 이상적인 경우, 액적이 빔 밖으로 산란시킨 빛은 카메라에 들어오지 않는다. 그러면 τ는 참 소광값이다.
- 실제 장치에서는 산란광의 일부가 카메라에 들어온다. 이 빛이 I를 높이므로 **측정 τ는 참 τ보다 낮다**.
- 이 효과는 τ가 클수록(산란 횟수 증가), 디퓨저 각이 클수록(비스듬히 들어오는 빛 증가), 렌즈의 수집각이 클수록(산란광을 더 많이 받음) 커진다.

### 2.3 디퓨저 반각

- 디퓨저는 광원의 빛을 퍼뜨린다. sprayod는 **반각**, 즉 디퓨저 전체 각의 절반을 쓴다.
- 예: 전체 각 20° 디퓨저 → **10** 입력.
- 디퓨저 데이터시트의 각도 정의를 확인해야 한다. 전체 각을 반각 자리에 넣으면 오차가 크다.
- 검증 범위: **0–30°**.

### 2.4 수집각(collection angle) θc

렌즈는 원뿔 안의 빛을 모은다. 이 원뿔의 반각이 수집각 θc이다. sprayod의 카메라 입력은 이 θc이다.

<div class="formula">θc = atan(D / (2z))</div>

- D = 입사동 지름(mm), z = 분무 면에서 렌즈까지의 작동 거리(mm).
- **직접 입력:** θc를 도(°)로 넣는다. GUI: "Enter the collection angle directly"를 체크. CLI: `--collection-angle`.
- **렌즈 입력:** 초점거리 f(mm), F수 N, z를 넣는다. D = f / N이므로 tan θc = f / (2 N z)로 계산한다. z 대신 배율 m을 주면 얇은 렌즈 식 z = f (1 + m) / m을 쓴다.
- 이 식은 축 위(on-axis) 근사이다. 광축 밖 점에서 수집 원뿔이 달라지는 효과는 무시한다.

| 예 | f | N | z | θc |
|---|---|---|---|---|
| 사용자 카메라 | 85 mm | 2.8 | 500 mm | **1.739°** |
| 시뮬레이션 카메라 | 135 mm | 2.8 | 1230 mm | **1.123°** |

- θc가 클수록 렌즈가 산란광을 더 많이 받아 편향이 크다.
- 검증 범위: **θc 0.394–3.141°**. 시뮬레이션은 135 mm 렌즈, 1230 mm 거리에서 F 1–8을 썼다. GUI는 θc를 바로 보여 주고, 범위 밖이면 그 줄을 빨간색으로 표시한다.
- 모델은 그 135 mm 렌즈의 F수를 입력으로 쓴다. sprayod는 θc를 내부에서 그 F수로 바꾼다(`metadata.json`의 `internal_ref_fstop`). 입력값이 아니다.

### 2.5 액적 직경과 Q_ext

- d는 대표 액적 직경(µm)이다 (예: Sauter 평균 직경). 검증 범위: **2.5–21.5 µm**.
- 시뮬레이션은 단분산 구(직경 하나)를 썼다.
- Q_ext는 액적 하나의 Mie 소광 효율이다. PLVF 입력에서만 필요하다.
- `auto`는 공기 중 525 nm, n = 1.395 조건으로 Mie 이론에서 Q_ext를 계산한다. 예: **Q_ext(7 µm) ≈ 1.985**.

### 2.6 PLVF (투영 액체 체적)

PLVF는 시선 방향으로 투영한 면적당 액체 체적이다 (mm³/mm² = mm). 단분산 액적이면 다음 식이 성립한다.

<div class="formula">τ = 3 · Q_ext / (2d) · PLVF</div>

- d와 PLVF는 같은 길이 단위여야 한다. 단위 변환은 sprayod가 한다. d는 항상 µm이고, PLVF 단위(mm 또는 um)는 사용자가 선택한다.
- 예: PLVF = 0.001 mm = 1 µm, d = 7 µm, Q_ext = 1.985 → τ = 3 × 1.985 / 14 × 1 = 0.425.

### 2.7 검증 범위

| 물리량 | 범위 | 범위 밖일 때 |
|---|---|---|
| 디퓨저 반각 | 0–30° | 오류, 실행 안 함 |
| 수집각 θc | 0.394–3.141° | 오류, 실행 안 함 |
| 액적 직경 d | 2.5–21.5 µm | 오류, 실행 안 함 |
| 참 OD (학습 범위) | 0–8 | 해당 화소에 플래그 비트 1, 값은 곡선 끝값 |
| 파장 / 굴절률 | 525 nm / 1.395 | 경고 (5 nm 또는 0.02보다 많이 다를 때) |

### 2.8 모델 (Model)

- 배포 모델 이름은 **a2_mlp**이다. 두 부분으로 되어 있다: Nunes 단일 산란비 **R**과 5개 MLP 앙상블(3 × 128)의 잔차 r. 시뮬레이션 16 192점(960 조건)으로 학습했다. τ_true = τ_meas / R + r.
- R은 조건마다 한 번 계산한다. 약 **3초** 걸린다. 그래서 프로그램을 켠 뒤 첫 실행이 더 느리다.
- 모델은 측정 τ에서 참 τ로 가는 곡선을 만든다. 이 곡선을 화소마다 적용한다.
- 새 시뮬레이션으로 한 독립 검증(V2d, 48 run, 중심 1 mm ROI, 1회 채점): RMSE **0.160** (60 % ROI **0.134**). 비교한 5개 방법 중 가장 낮다(이전 ExtraTrees 표 0.195, v1 표 0.393). 그러나 미리 고정한 SOTA 규칙은 최선의 다른 방법과의 차이에 대한 95 % bootstrap CI가 0보다 작아야 한다. CI는 [−0.078, +0.011]이므로 판정은 **"not SOTA"**이다.
- 이전 ExtraTrees 표는 V2c 검증에 실패했다(Gate 1, Gate 2 모두 RMSE **0.154**, 기준 0.132).
- τ가 클수록 오차가 커진다: 참 τ 구간별 V2d RMSE 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8). 신뢰 범위: 측정 τ ≤ 1 (그 위는 플래그 비트 8).
- 참 OD를 아는 실험과 비교한 적은 없다. 자세한 내용: `docs/results/2026-11-20-v2d-sota.md`.

## 3. 설치와 실행

1. 연구실에서 zip 파일 `sprayod-gui-<version>-win64.zip`을 받아 폴더에 압축을 푼다. 폴더 안의 파일은 모두 함께 둔다.
2. `sprayod-gui.exe`를 더블클릭한다. 설치와 Python은 필요 없다. 처음 실행할 때는 몇 초 걸릴 수 있다.
3. 이 exe에는 코드 서명이 없다. Windows SmartScreen이 "Windows의 PC 보호" 창을 띄울 수 있다. **추가 정보**를 누른 뒤 **실행**을 누른다. 연구실에서 받은 zip 파일일 때만 이렇게 한다.

폴더 구성은 다음과 같다.

| 항목 | 내용 |
|---|---|
| `sprayod-gui.exe` | 프로그램 |
| `README_KO.txt`, `README_EN.txt` | 짧은 안내 |
| `sprayod_사용자_설명서.pdf`, `sprayod_User_Guide.pdf` | 이 설명서 (한국어, 영어) |
| `examples\g2_plvf` | 실제 분무 시험 세트 (6장) |
| `LICENSES` | 라이선스 문서 |
| `BUILD_VERSIONS.txt` | exe에 들어 있는 Python과 패키지 버전 |
| `_internal` | 프로그램 파일. 바꾸지 않는다. |

**자체 시험(self-test).** 이 명령은 창을 열지 않고 exe를 점검한다. exe 폴더에서 명령 프롬프트를 열고 다음을 입력한다.

```
sprayod-gui.exe --self-test C:\temp\sprayod-selftest
```

결과는 지정한 폴더의 `selftest.json`에 저장된다. `"ok": true`이면 결과가 이 버전의 기준값과 같다는 뜻이다. 종료 코드 0 = 같음, 1 = 오류(`selftest_error.txt` 참고), 2 = 명령에 폴더가 없음, 3 = 기준값과 다름. 자체 시험은 내장된 합성(SYNTHETIC) 데이터를 쓴다. 프로그램이 올바르게 실행되는지만 확인하며, 실험 대비 정확도는 확인하지 않는다.

## 4. GUI 사용 순서

![빈 창](img/01_empty_window.png){: .fig-res}

<p class="caption">그림 2. 시작 직후의 창. 왼쪽: 네 그룹(Input, Spray, Collection angle, Output)으로 된 입력란, Run·Export 버튼, 진행 막대, 상태 줄. 오른쪽: 결과 영역(실행 전에는 비어 있음).</p>

네 그룹을 위에서 아래로 채운 뒤 **Run**을 누른다. 항목 이름 위에 마우스를 올리면 도움말(tooltip)이 보인다. 화면 문구는 영어이다. Windows 한국어 글꼴에서는 경로의 역슬래시(`\`)가 ₩로 보인다.

### 4.1 Input (입력)

![Input 그룹](img/02_input.png){: .fig-sm}

**Input type**을 고른다. 입력란은 그 유형에 필요한 항목만 보여 준다.

| Input type | 데이터 | 언제 쓰나 | 추가 항목 |
|---|---|---|---|
| `raw` | 카메라 영상 I와 I0 | 원본 영상이 있을 때 | Reference image I0 또는 I0 frames (필수), Dark image, Dark frames, ROI, Saturation level |
| `odmap` | OD 지도 | 다른 소프트웨어로 OD를 이미 계산했을 때 | OD logarithm base (필수) |
| `plvf` | PLVF 지도 | 가공된 PLVF 데이터만 있을 때 | PLVF unit (필수), Q_ext |

- **Input file**: 파일 하나 또는 영상 폴더(**Folder…** 사용). 전체 스택(프레임, 높이, 너비)을 파일 하나로 준다.

| 입력 | 설명 |
|---|---|
| `.npy`, `.npz`, `.mat`(v5, v7.3), `.tif` | 배열 또는 스택 하나. MATLAB 셀 배열 프레임도 읽는다. |
| `.cine` | Phantom 고속 카메라 영상: 16비트 비압축 흑백만 지원 (예: 12비트 영상; 8비트, 압축, 컬러 파일은 거부). 값 = 원시 계수 − 흑 레벨. 고른 프레임만 읽는다. |
| 영상 폴더 | 프레임마다 흑백 영상 하나: `.png`, `.tif`/`.tiff`, `.bmp`, `.jpg`/`.jpeg`. 폴더 하나에 한 종류만. 자연 이름 순서(f_2가 f_10보다 앞). 16비트 TIFF/PNG는 값을 그대로 유지한다. |

- **JPEG**는 손실 압축이라 밝기 값이 바뀌고 OD가 치우친다. 읽기는 하지만 "JPEG is lossy; intensities are changed; OD is biased" 경고를 낸다. 가능하면 PNG나 TIFF를 쓴다.
- **AVI, MP4는 지원하지 않는다.** 압축된 8비트 영상을 저장하므로 압축이 밝기 값을 바꾸고, 8비트는 OD에 너무 적다. 카메라 소프트웨어에서 `.cine`, TIFF, PNG로 내보낸다.
- 컬러(RGB)와 팔레트 영상은 거부한다. 값이 밝기가 아니기 때문이다.
- **Frames (start:stop[:step])**: 쓸 입력 프레임. 첫 프레임은 0이고 stop은 포함하지 않는다: `200:400` = 프레임 200–399. step은 선택: `0:1000:10` = 10프레임마다 하나. 비우면 전체 프레임. float32로 4 GB가 넘는 `.cine`는 프레임 범위가 필요하다.
- **Dataset key**: 파일 안의 변수 이름 (예: `plvf`, `PLVF`). 변수가 하나뿐인 파일은 비워 둬도 된다.
- **OD logarithm base**(`odmap`)와 **PLVF unit**(`plvf`)에는 기본값이 없다. 반드시 골라야 한다.
    - OD 밑을 잘못 고르면 **2.3배**(ln 10) 오차가 생긴다.
    - PLVF 단위(mm와 um)를 잘못 고르면 **1000배** 오차가 생긴다.
- **Extinction efficiency Q_ext**(`plvf`): `auto` 또는 숫자. PLVF 파일을 만들 때 쓴 Q_ext와 같은 값을 넣는다.
- `raw` 전용: **ROI** `y0:y1,x0:x1`을 주면 ROI 평균으로 프레임마다 OD 하나를 낸다. **Saturation level**을 주면 I0가 그 값 이상인 화소에 플래그를 붙인다.
- `raw` 전용: **I0 frames** (Frames와 같은 형식). I0 = 이 프레임들의 평균. **Reference image I0**를 비우면 입력 파일에서 읽는다 (예: 같은 영상의 분사 전 프레임). I0 파일을 주면 그 파일에서 읽는다 (이때도 평균한다). cine I0에 Saturation level을 비우면 헤더의 WhiteLevel − BlackLevel을 쓴다. **Dark frames**도 같다. I0 프레임이 입력 프레임과 겹치면 경고가 나온다.

### 4.2 Spray (분무)

![Spray 그룹](img/03_spray.png){: .fig-sm}

- **Diffuser half-angle (°)**: 디퓨저 전체 각의 절반. 20° 디퓨저 → 10.
- **Droplet diameter (µm)**: 대표 직경 (Sauter 평균).
- **Wavelength (nm)**, **Particle refractive index**: 525와 1.395를 그대로 둔다. 시뮬레이션이 이 값을 썼다. 다른 값은 경고를 낸다.

### 4.3 Collection angle (수집각)

![Collection angle 그룹](img/04_camera.png){: .fig-sm}

- 직접 입력: "Enter the collection angle directly"를 체크하고 **Collection angle θc (°)**를 넣는다. 렌즈 입력란은 숨겨지고 쓰이지 않는다.
- 렌즈 입력(기본): **Focal length (mm)**, **F-number**, **Working distance (mm)**를 넣는다. 또는 "Use magnification instead of working distance"를 체크하고 **Magnification**을 넣는다.
- 입력란 아래 줄에 θc가 바로 표시된다(예: "θc = 1.739°"). Run을 누르기 전에 확인한다.
- θc가 0.394–3.141° 밖이면 줄이 빨간색이 되고 "(outside 0.394–3.141°)"이 붙는다. 이 상태로 실행하면 범위 오류로 멈춘다.

![Collection angle 범위 밖](img/04b_camera_outside.png){: .fig-sm}

<p class="caption">그림 3. f = 135 mm, 1230 mm에서 F수 16 → θc = 0.196517°: 0.394–3.141° 범위 밖 (빨간 줄).</p>

### 4.4 Output (출력)

![Output 그룹](img/05_output.png){: .fig-sm}

| 항목 | 기본값 | 뜻 |
|---|---|---|
| Output folder | 비어 있음 | 결과 폴더. 비어 있으면 Export 때 폴더를 묻는다. |
| Output format | `npz` | 배열 형식 `npz`, `tif`, `mat` |
| Frame PNGs | 꺼짐 | 프레임마다 PNG 하나 (측정 \| 보정 τ), `images` 폴더 |
| GIF animation | 꺼짐 | `animation.gif` 하나, `images` 폴더 |
| Colour scale | fixed 0–8 | `fixed 0–8`: 모든 프레임에 τ 0–8. `auto`: 0부터 보정 τ의 99번째 백분위수까지 (최소 0.1) |
| Frame rate (Hz) | 비어 있음 | 카메라 프레임 속도. 넣으면 라벨에 ms 단위 시간이 표시된다. 비우면 프레임 번호 (`.cine`: 파일 헤더로 계산한 카메라 트리거 기준 시간). |
| Time of first frame (ms) | 0 | 0: 첫 프레임 기준 시간 (분사 시작 시점은 모름) |
| GIF fps | 10 | 재생 속도, 0 초과 50 이하 |
| GIF: every Nth frame | 1 | GIF에 1, 1+N, 1+2N, … 번째 프레임만 쓴다. |

- **ECN Spray G2 데이터의 프레임 속도: 67200 Hz.** 연속 프레임 스택(예: G2 400 프레임 전체)에만 쓴다. k번째 프레임의 시간은 1000 × (k − 1) / 67200 ms이다.
- 4프레임 시험 세트(6장)는 연속 프레임이 아니다 (셀 36, 53, 86, 120). 프레임 속도를 넣으면 시간 라벨이 틀린다. 비워 둔다.
- 400 프레임이면 "GIF: every Nth frame"을 4 이상으로 한다. GIF 한 프레임이 1000 × 480 화소라서 전체 프레임 GIF는 크고 느리다.
- Output 그룹을 바꿔도 결과는 지워지지 않는다. 실행 후에 바꿔도 된다.

### 4.5 고속 카메라 영상(.cine)과 같은 영상의 I0

예: 메탄올 분무의 확산 배경광(DBI) 소광 촬영, `MeOH_Norm_Ta333_Tf293_Pa100_DEG00_(1).cine` (Phantom, 512 × 512 화소, 12비트, 초당 17000 프레임, 201 프레임, 흑 레벨 64).

1. 분무가 없는 프레임을 찾는다. 프레임별 평균 밝기를 프레임 번호에 대해 그린다. 프레임 0–3은 분사 전이다 (연구실 MATLAB 분석도 Io에 프레임 1:4를 쓰며, 여기서는 `0:4`). 프레임 5부터 영상이 어두워지고, 가장 어두운 프레임은 약 45이다.
2. Input type `raw`, Input file: 이 cine 파일, **Frames** `4:70` (66 프레임).
3. **Reference image I0**는 비우고 **I0 frames**에 `0:4`. I0는 분사 전 4 프레임의 평균이 된다.
4. Spray: 직경 10 µm (이 데이터에 대한 연구실 가정). 반각 10과 카메라 135 mm, f/2.8, 1230 mm는 자리표시 값이다. 실제 값을 넣는다.
5. Output: Frame PNGs를 켠다. Frame rate는 비워 둔다. 라벨은 카메라 트리거 기준 시간(영상 번호 / 17000 Hz; 프레임 45 = 2.647 ms)을 보여 준다.

결과 (저자 PC에서 1회 실행, 2026-10-16): 영상 포함 66 프레임에 약 10 s, 플래그 화소 1.1 %, 측정 τ 최대 4.8. 측정 τ는 원시 값으로 직접 계산한 −ln((D − 64)/(Io − 64))와 같다 (차이 1e-6 미만). 흑 레벨을 빼지 않으면(연구실 매크로처럼 원시 값 사용) 분무 영역의 τ가 평균 약 18 % 작아진다.

값은 흑 레벨을 뺀 카메라 계수(raw − 64)이며 잘라내지 않는다. I0 포화 플래그는 WhiteLevel − BlackLevel = 4000을 자동으로 쓴다.

파일 전체가 float32로 4 GB 안에 들어가야 한다. 더 긴 영상은 프레임 범위를 고른다.

### 4.6 Run (실행)

**Run**을 누르면 계산이 백그라운드에서 돈다. 진행 막대와 상태 줄이 단계(Loading, Converting, Correcting, Finishing)를 보여 준다.

- 항목이 비었거나 틀리면 "Fix these fields: …" 메시지가 고칠 항목을 알려 준다. 실행하지 않는다.
- 조건이 검증 범위 밖이면 "Run failed" 메시지가 범위를 알려 준다.
- 끝나면 상태 줄에 예를 들어 "Done: 4 frames, θc = 1.123°, flagged pixels 0.9%. Press Export to save."가 나온다.
- 실행 후 Input, Spray, Collection angle 항목을 바꾸면 결과가 지워지고 Export가 비활성화된다. Run을 다시 누른다.

### 4.7 결과 영역

![결과](img/07_results_panel.png){: .fig-res}

<p class="caption">그림 4. 시험 세트 결과, 프레임 2/4 (셀 53).</p>

- **Flagged: x %** (위쪽): 플래그가 하나라도 붙은 화소의 비율 (전체 화소 기준)과 경고.
- **Frame 슬라이더**: 프레임 선택. 처음에는 평균 측정 τ가 가장 큰 프레임을 보여 준다.
- **Measured τ / Corrected τ**: 선택한 프레임의 영상. 색 범위 0–8. 보기용이다. NaN 화소는 자홍색이다.
- **Histogram**: 전체 프레임의 측정 τ(파랑)와 보정 τ(빨강) 분포.
- **Correction curve**: 현재 조건의 변환 곡선, 측정 τ → 보정 τ (빨강). 점선은 항등선(보정 없음)이다.
- **회색 영역**은 "outside supported range (table limit, not physical)", 즉 지원 범위 밖이다. 이곳에서는 표가 한계값(8 근처의 평평한 부분)을 준다. 이 영역의 화소에는 플래그 비트 1이 붙는다.

### 4.8 Export (저장)

**Export…**를 누른다. 상태 줄에 예를 들어 "Saved 6 files to … and 5 images to …\images"가 나온다.

![저장 완료](img/08_export_done.png){: .fig-md}

<p class="caption">그림 5. 저장 후의 창 (왼쪽 아래 상태 줄).</p>

| 파일 | 내용 |
|---|---|
| `tau_true.npz` (`.tif`, `.mat`) | 보정 OD (자연로그) |
| `flags.npz` | 화소별 플래그 비트 (5장) |
| `plvf_true.npz` | 보정 PLVF (plvf 입력일 때만, 입력과 같은 단위) |
| `metadata.json` | 모든 설정과 점검 결과 (5장) |
| `preview.png`, `preview.gif` | 빠른 확인용. 보기용이다. |
| `images\frame_0001.png` …, `images\animation.gif` | Frame PNGs / GIF animation을 켰을 때만. 보기용이다. |

- 폴더에 이전 실행 결과가 있으면 새 결과로 바꾸고, 이번에 쓰지 않은 이전 결과 파일은 지운다. 다른 파일은 건드리지 않는다.
- 이전 파일을 지울 수 없으면(예: 다른 프로그램에서 열려 있음) "Old files kept" 메시지가 그 파일을 알려 준다.

## 5. 결과 읽는 법

### 5.1 플래그 비트

`flags`의 각 화소 값은 비트의 합이다 (예: 3 = 1 + 2).

| 비트 | 뜻 |
|---|---|
| 1 | 측정 τ가 이 조건의 지원 범위 밖이다: 상한보다 크거나, 하한보다 0.25 넘게 작다. 배경 잡음으로 생긴 작은 음수 τ(−0.25까지)는 플래그를 붙이지 않으며, 보정값은 약 0이다. |
| 2 | 측정 τ가 NaN이다 (예: I가 0 이하). |
| 4 | I0 화소가 포화되었다 (raw 입력에 saturation level을 줬을 때). |
| 8 | 측정 τ가 모델의 신뢰 범위(모델 카드의 `trusted_tau_meas_max`)보다 크다. 플래그는 측정 τ 기준이다. 배포 카드는 배포 모델(a2_mlp)의 V2d 시험(중심 1 mm ROI)에 V2c 규칙을 적용해 이 값을 1.0으로 둔다: 0부터 RMSE ≤ 0.132를 만족하는 가장 높은 측정 τ 구간이 0–1이다. 참고로 V2d RMSE를 **참** τ 구간(측정 τ 구간이 아님)으로 나누면 0.047 (0–1), 0.059 (1–2), 0.073 (2–4), 0.190 (4–6), 0.216 (6–8)이다. 이전 모델도 같은 상한이었다(S1의 V2c 시험, A1의 V2b 시험). 보정값은 그대로 계산되며, 더 큰 예상 오차를 감안해 쓴다. |

- `flag_fraction`(`metadata.json`)과 GUI의 "Flagged"는 플래그가 하나라도 붙은 화소의 비율이며 **전체 화소** 기준이다. 대부분이 배경 화소인 경우가 많으므로 분무 영역 안의 비율도 확인한다.
- **비트 1, 2, 4가 붙은 화소는 정량 분석에 쓰지 않는다.** 비트 8만 붙은 화소는 값이 틀린 것이 아니라 예상 오차가 크다는 뜻이다.

### 5.2 지원 범위 위의 값은 모델 한계값이다

- 모델은 참 τ 0–8(시뮬레이션 범위)을 다룬다.
- 작은 τ: 학습점은 참 OD 0.5부터 시작한다. 그 아래에서 곡선은 0에서 시작하는 직선(모델 카드의 origin rule)이며 학습된 값이 아니다. 예: HA 30°, F 2.8, d 7 µm에서 측정 τ 0.03 / 0.05 / 0.10은 0.148 / 0.247 / 0.496이 된다.
- 측정 τ가 지원 범위를 넘으면 곡선 끝값(최대 8)을 받는다. 곡선은 그 위에서도 8을 향해 계속 오르고 이 화소들에는 플래그가 붙는다. 항상 8 근처의 평평한 영역으로 보이는 것은 아니다. **이 값은 물리적인 값이 아니다.** "참 τ가 크지만 얼마나 큰지는 모델이 알 수 없다"는 뜻일 뿐이다.

### 5.3 metadata.json

`metadata.json`에는 다음이 기록된다.

- 모든 인자 (입력 파일, key, 유형, 단위 또는 밑, 반각, 직경, 카메라, Q_ext, 출력 형식)
- 카메라 결과 (`collection_half_angle_deg`, 입력 방식 `camera_input`: `angle` 또는 `lens`, `internal_ref_fstop`, `working_distance_mm`)와 실제 사용한 Q_ext 값
- 경고와 `flag_fraction`
- sprayod 버전, 모델 파일의 SHA-256 해시(`model_sha256`)와 모델 카드의 해시(`card_sha256`)
- 사용한 프레임(`input_frames`), I0와 dark의 출처(`i0_source`, `dark_source`: 파일, 프레임, 평균한 개수), cine 헤더(`input_cine`), 폴더 입력일 때 파일 순서
- 영상을 저장했을 때 영상 설정, 시각(UTC)

`metadata.json`은 결과와 함께 보관한다. 숫자가 어떻게 나왔는지 보여 주는 기록이다. 이 파일이 없으면 결과를 재현하거나 검토할 수 없다.

### 5.4 영상은 보기용이다

`preview.*`와 `images` 폴더의 파일은 컬러 그림이다. 값은 반올림되고 색 범위로 잘린다. 정량 분석에는 `tau_true`, `plvf_true`, `flags`를 쓴다.

## 6. 예제: examples\g2_plvf

exe 폴더에는 실제 분무 시험 세트 `examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz`가 있다. iso-octane ECN Spray G2 PLVF 400 프레임 중 4 프레임(셀 36, 53, 86, 120)이며 단위는 mm이다. 이 세트로 내 PC에서 exe가 제대로 도는지 확인한다.

| 단계 | 항목 | 값 |
|---|---|---|
| 1 Input | Input type | `plvf` |
| | Input file | `examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz` |
| | Dataset key | `plvf` |
| | PLVF unit | `mm` |
| | Extinction efficiency Q_ext | `auto` (→ 1.985) |
| 2 Spray | Diffuser half-angle (°) | `10` (20° 디퓨저, 작업 가정) |
| | Droplet diameter (µm) | `7` |
| | Wavelength / refractive index | `525` / `1.395` (기본값) |
| 3 Collection angle | Focal length / F-number / Working distance | `135` / `2.8` / `1230` → θc = 1.123° |
| | 또는 Collection angle θc (°) 직접 입력 | `1.122813596` |
| 4 Output | Output folder, format | 아무 폴더, `npz` |
| | Frame rate (Hz) | 비워 둠 (4 프레임이 연속이 아님) |

예상 결과 (분무 영역 = 측정 τ > 0.05):

| 프레임 (셀) | 평균 측정 τ | 평균 보정 τ | 플래그된 분무 화소 |
|---|---:|---:|---:|
| 1 (36) | 1.710 | **3.593** | 18.8 % |
| 2 (53) | 1.316 | **2.779** | 10.7 % |
| 3 (86) | 0.550 | **1.139** | 0 % |
| 4 (120) | 0.238 | **0.528** | 0 % |

- GUI에는 "Flagged: 0.87%"가 표시된다. 이것은 4 프레임 **전체 화소** 기준이다. 위 표는 분무 화소만 기준으로 한 비율이다.
- 프레임 36과 53은 분사 초기이다. 노즐 근처의 밀한 코어는 측정 τ가 지원 범위를 넘는다. 이 프레임의 분무 화소 중 18.8 %와 10.7 %에 플래그 비트 1이 붙고, 보정값은 곡선 끝값(최대 8)이다. 이 화소들은 정량 분석에 쓰지 않는다.
- 프레임 86과 120은 모두 지원 범위 안에 있다.
- 이 조건에서 보정은 평균 τ를 약 2.2–2.4배로 키운다.
- 이 세트는 프로그램이 실제 데이터에서 돈다는 것을 보여 줄 뿐, 보정을 검증하지는 않는다. 이 분무에는 독립적인 참 OD가 없다. 반각과 카메라 값은 작업 가정이다.
- 정확한 값과 `tau_true`의 SHA-256은 `examples\g2_plvf\expected_summary.json`에 있다.
- 데이터는 KAIST CNP² 연구실 소유이다. 연구실 밖으로 공유하기 전에 연구실에 문의한다.

## 7. 한계와 올바른 사용법

- **시뮬레이션 기반.** 모델은 Multi-Scattering 웹 소프트웨어의 몬테카를로 시뮬레이션(Jönsson & Berrocal, *Opt. Express* 28, 37612 (2020))으로 학습한 a2_mlp이다: Nunes 단일산란 비율 R(조건마다 1회 계산)과 MLP 앙상블 잔차. V2d 시뮬레이션 hold-out에서 비교 방법 중 RMSE가 가장 낮지만(0.160), 고정 규칙으로는 "not SOTA"이다.
- **실험 대비 절대 정확도를 주장하지 않는다.** 참 OD를 아는 실험과 비교한 적이 없다.
- **균일 슬래브 모델을 화소마다 적용.** 시뮬레이션은 균일한 액적 층을 썼다. 실제 분무는 균일하지 않다. 화소별 보정은 근사이다.
- **파장 하나, 액체 하나.** 525 nm, n = 1.395. 다른 값은 경고를 내며 보정이 편향될 수 있다.
- **단분산 구.** 실행마다 직경 하나. 실제 분무는 크기 분포를 가진다.
- **PLVF는 검증이 아니다.** PLVF는 가공 데이터이다. sprayod는 PLVF를 만들 때와 같은 Mie·고정 직경 가정으로 τ를 되돌린다. 결과는 상대적인 시연으로 본다.
- **카메라 배치를 기록한다.** 실험마다 초점거리, F수, 작동 거리(또는 배율)를 적어 둔다. θc는 이 셋 모두에 따라 달라진다.
- **경고를 확인한다.** 상태 줄, 결과 영역, `metadata.json`에 나온다.
- **수치를 보고하기 전에 플래그를 확인한다.**

## 8. 문제 해결 / 자주 묻는 질문

| 메시지 또는 문제 | 원인과 조치 |
|---|---|
| "Fix these fields: …" | 필수 항목이 비었거나 숫자가 잘못되었다 (예: 소수점 대신 쉼표). 표시된 항목을 고친다. |
| "Run failed": "… outside validated range …" | 반각, 수집각 θc, 직경이 검증 범위(2.7절) 밖이다. 반각(전체 각이 아님)과 카메라 값을 확인한다. |
| "… key 'x' not found; available keys: […]" | Dataset key가 파일에 없다. 목록의 이름 중 하나를 쓴다 (예: MAT 파일의 `PLVF`, 대소문자 구분). |
| "… key is required; available keys: […]" | 파일에 변수가 둘 이상이다. Dataset key를 넣는다. |
| "--roi … exceeds the image size …" | ROI가 영상 밖이다. 높이 × 너비 안의 y0:y1,x0:x1을 쓴다. |
| "Old files kept", 또는 "Access is denied"나 "being used by another process"가 들어간 "Export failed: …" | 결과 파일이 다른 프로그램(MATLAB, 이미지 뷰어, Excel)에서 열려 있다. 닫고 다시 저장한다. |
| "Windows의 PC 보호" | SmartScreen. 추가 정보 → 실행 (연구실에서 받은 zip일 때만). |
| GIF 저장이 느리거나 GIF가 크다 | "GIF: every Nth frame"을 4 이상으로 하거나 PNG만 저장한다. |
| "Inputs changed. Press Run again before exporting." | 실행 후 입력을 바꿨다. Run을 다시 누른다. |
| "… frames of … need … GB as float32 …" | 고른 범위가 너무 크다. Frames에 더 작은 범위를 넣는다 (예: `1200:1700`). |
| "… the folder mixes image types …" | 폴더 하나에 영상 종류 하나만 둔다. |
| "… colour image …" 또는 "… palette …" | 프레임을 흑백 영상으로 저장한다. |
| "--i0 or --i0-frames is required …" | `raw`에는 Reference image I0 또는 I0 frames가 필요하다. |

## 9. 라이선스와 문의

- sprayod: MIT 라이선스 (`LICENSES\LICENSE.txt`).
- `.cine` 파일은 pycine(LGPL v3)으로 읽는다. pycine는 `_internal\pycine`의 별도 Python 파일 폴더이므로 바꿀 수 있다.
- GUI는 PySide6를 통해 Qt를 쓰며 LGPL v3를 따른다. 라이선스 문서는 `LICENSES` 폴더에 있다: `LGPL-3.0.txt`, `GPL-3.0.txt`, `THIRD_PARTY_NOTICES.txt`. exe는 폴더 형태 빌드이므로 `_internal`의 Qt DLL을 같은 Qt 버전의 직접 빌드한 DLL로 바꿀 수 있다.
- 시뮬레이션 참고문헌: Jönsson & Berrocal, *Opt. Express* 28, 37612 (2020).
- 시험 세트 참고문헌: Hwang et al., *Fuel* 280 (2020) 118359.

**문의:** KAIST CNP² 연구실 담당자에게 문의.
