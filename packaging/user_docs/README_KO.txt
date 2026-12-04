sprayod - 분무 광학 깊이의 다중 산란 보정
=================================================================

하는 일
분무 소광 측정에서 산란된 빛의 일부가 카메라에 들어오면 측정 광학 깊이
(OD, tau = -ln(I/I0), 자연로그)가 실제보다 낮아진다. sprayod는 화소마다
측정 OD를 참 OD로 변환한다. 변환은 디퓨저 반각, 카메라의 수집 반각(collection angle) θc,
액적 직경에 따라 달라진다. 변환 관계는 몬테카를로 시뮬레이션(Multi-Scattering,
Jonsson & Berrocal, Opt. Express 28, 37612 (2020))으로 만들었다.

실행
1. 연구실에서 받은 zip 파일의 압축을 푼다. 폴더 안 파일은 모두 함께 둔다.
2. sprayod-gui.exe를 더블클릭한다. 설치와 Python은 필요 없다.
3. 코드 서명이 없어 Windows SmartScreen이 "Windows의 PC 보호" 창을 띄울 수
   있다. "추가 정보" -> "실행"을 누른다. 연구실에서 받은 zip일 때만 그렇게 한다.

네 단계 (창 왼쪽, 위에서 아래로) -> Run -> Export
1. Input:  입력 유형 raw / odmap / plvf, 파일, dataset key.
           Phantom .cine와 영상 폴더(.png/.tif/.bmp/.jpg)도 가능; I0 frames = 같은 영상에서 I0.
           odmap: OD 밑(e 또는 10)을 꼭 선택 (잘못 고르면 2.3배 오차).
           plvf:  PLVF 단위(mm 또는 um)를 꼭 선택 (잘못 고르면 1000배 오차).
2. Spray:  디퓨저 "반각" (20도 디퓨저 -> 10), 액적 직경(um).
           파장 525 nm, 굴절률 1.395는 그대로 둔다.
3. Collection angle: 카메라의 수집 반각 θc.
           "Enter the collection angle directly"를 체크하고 θc(도)를 직접 넣거나,
           초점거리 f, F수 N, 작동 거리 z(또는 배율)를 넣는다.
           θc = atan(D / (2z)), D = f / N (축 위 근사).
           θc 줄을 확인한다. 0.394–3.141° 밖이면 빨간색이다.
4. Output: 폴더, 형식(npz / tif / mat), 필요하면 프레임 PNG와 GIF.
Run을 누르고 결과를 확인한 뒤 Export를 누른다.

설치 확인: examples\g2_plvf
설정: input type plvf, 파일 examples\g2_plvf\iso_octane_G2_PLVF_4frames.npz,
key plvf, PLVF unit mm, Q_ext auto, half-angle 10, diameter 7,
focal length 135, F-number 2.8, working distance 1230 (θc = 1.123°).
분무 영역(측정 tau > 0.05)의 예상 평균 tau, 측정 -> 보정:
  프레임 1 (셀 36):  1.710 -> 3.593   (분무 화소 18.8 % 플래그)
  프레임 2 (셀 53):  1.316 -> 2.779   (10.7 % 플래그)
  프레임 3 (셀 86):  0.550 -> 1.139   (0 %)
  프레임 4 (셀 120): 0.238 -> 0.528   (0 %)
GUI에는 "Flagged: 0.87%"(전체 화소 기준)가 표시된다.
창 없이 자체 시험(self-test) (결과: C:\temp\sprayod-selftest\selftest.json,
"ok": true = 기준값과 같음):
  sprayod-gui.exe --self-test C:\temp\sprayod-selftest

PNG와 GIF 영상
Output 그룹에서 "Frame PNGs" 또는 "GIF animation"을 체크한다. 영상은 출력
폴더의 "images" 폴더에 저장되며 보기용이다.
Frame rate: ECN Spray G2 카메라는 67200 Hz. 연속 프레임에만 쓴다.
examples\g2_plvf는 4 프레임이 연속이 아니므로 비워 둔다.
400 프레임이면 "GIF: every Nth frame"을 4 이상으로 한다.

가장 중요한 한계
- 시뮬레이션 기반이다. 실험 대비 절대 정확도를 주장하지 않는다.
- 균일 슬래브로 학습했다. 화소별 적용은 근사이다.
- 검증 범위: 반각 0-30도, collection angle θc 0.394–3.141°
  (시뮬레이션은 135 mm 렌즈, 1230 mm 거리에서 F 1-8을 썼다), 직경 2.5-21.5 um,
  525 nm, n = 1.395, 단분산 구, 참 OD 0-8.
- 플래그 비트 1 = 지원 범위 밖: 값은 모델 한계값(최대 8)이며 물리값이 아니다.
  플래그가 붙은 화소는 정량 분석에 쓰지 않는다.
- PLVF 입력 결과는 상대적 시연이며 검증이 아니다.
- 모든 결과와 함께 metadata.json을 보관한다.

자세한 정보
사용자 설명서(PDF, 이 폴더): sprayod_사용자_설명서.pdf (한국어),
                             sprayod_User_Guide.pdf (영어).
라이선스: LICENSES 폴더 (sprayod MIT, Qt/PySide6 LGPL v3).
버전: BUILD_VERSIONS.txt.

문의
KAIST CNP^2 연구실 담당자에게 문의.
