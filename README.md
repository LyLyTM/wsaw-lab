# wsaw-lab — Weakly self-avoiding walk trên Z: tốc độ thoát có đơn điệu theo mức phạt tự giao?

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Yucheng Liu, *Discrete-time weakly self-avoiding walk on Z has strictly monotone
escape speed* (arXiv:2612.36170, nộp 22/12/2026). **Chỉ abstract được đọc**: lab
không tái lập chứng minh của tác giả (stochastic dominance của tổng local time
đỉnh có điều kiện theo local time cạnh, nối tiếp Greven–den Hollander 1993 và
kết quả thời gian liên tục 2024). Mọi con số dưới đây do benchmark của repo này
tính ra từ liệt kê exact mọi đường đi chân trời hữu hạn.

Abstract khẳng định: WSAW thời gian rời rạc trên Z thoát ra vô cực với tốc độ
tiệm cận xác định, và tốc độ đó tăng nghiêm ngặt theo tham số phạt tự giao.

## Mô hình lab

Đường đi `s_0=0, s_1, ..., s_n`, bước ±1. Bốn thống kê phạt được theo dõi cho
mọi đường đi:

- `I = Σ_x C(l_x, 2)` — cặp tự giao đỉnh (`l_x` = local time đỉnh);
- `J = Σ_e C(m_e, 2)` — cặp tự giao cạnh (`m_e` = local time cạnh);
- `R = n+1 − #đỉnh phân biệt` — số lần quay lại đỉnh đã thăm;
- `B` — số lần quay đầu ngay lập tức (backtrack).

Độ đo WSAW chân trời hữu hạn: `P(path) ∝ r^{K(path)}`, `r ∈ (0,1]`; `r=1` là
random walk đơn giản, `r` càng nhỏ phạt càng nặng. Mọi đường đi (`2^n`, n≤20)
được liệt kê một lần và gom theo `(I, J, R, B, |s_n|)`; mọi kỳ vọng là
`Fraction` exact. Lưu ý `Σ_x l_x² = n+1+2I`, nên phạt `Σ l_x²` với tham số `q`
cùng họ với phạt `I` tại `r=q²` (kiểm chứng trong test).

## Phát hiện chính (số exact từ `benchmarks/bench.py`, 8 bảng, ~10 giây)

1. **Đơn điệu mạnh hơn trung bình: stochastic dominance giữ ở chân trời hữu
   hạn.** Census n=2..20 × 4 kiểu phạt × 12 giá trị r: 836 phép so sánh kề,
   **0 vi phạm** đơn điệu của `E|s_n|`, **0 vi phạm** của mọi đuôi
   `P(|s_n| ≥ k)` khi phạt tăng, và `Cov(|s_n|, K) ≤ 0` ở mọi điểm lưới
   (đẳng thức đạo hàm `dE|s_n|/d log r = Cov(|s_n|, K)` kiểm exact trong test).
   Tức ở quy mô này tính đơn điệu của tốc độ thoát đã thấy ở toàn bộ phân phối
   của `|s_n|`, không chỉ trung bình. Ví dụ n=20, phạt đỉnh: tốc độ
   `E|s_20|/20` đi 0,176 (r=1) → 0,288 (0,9) → 0,446 (0,75) → 0,670 (0,5) →
   0,863 (0,25) → 0,962 (0,1).
2. **Chỉ phạt cặp tự giao mới cho tốc độ đạn đạo; phạt backtrack thì không.**
   Tại r=0,5, tốc độ n=8→20: phạt đỉnh 0,596→0,670 và phạt cạnh 0,597→0,699
   (tăng theo n, ngoại suy dốc `E|s_n|` giữa n=16→20 là 0,747 và cao hơn),
   trong khi phạt backtrack **sụp** 0,383→0,248 — đúng dấu hiệu vẫn khuếch tán
   (persistent random walk không thoát đạn đạo). Ngưỡng `r*(n)` cho tốc độ
   hữu hạn = 1/2: phạt đỉnh tăng 0,631→0,694 và phạt cạnh 0,625→0,698 khi
   n=8→20; phạt backtrack sụp 0,278→0,112.
3. **Phạt revisit có ngưỡng ghim tại r=1/2.** `r*(n)` của phạt revisit là
   0,500 / 0,488 / 0,491 / 0,497 tại n=8/12/16/20 — gần như không trôi theo n,
   khác hẳn ba kiểu còn lại; tại đúng r=0,5 tốc độ phẳng ~0,49 mọi n. Đây là
   quan sát census, gợi ý một cơ chế cân bằng riêng của thống kê
   `n+1−#phân biệt` đáng đào ở v0.2.
4. **Điều kiện hoá theo K không đơn điệu — trừ revisit/backtrack.**
   `E[|s_18| | I=k]` đổi chiều 23/65 bước kề và `E[|s_18| | J=k]` 37/91 bước,
   trong khi theo `R` và theo `B` giảm đơn điệu tuyệt đối 0/17 bước. Vậy tính
   đơn điệu ở phát hiện 1 không đến từ thứ tự điều kiện hoá đơn giản theo số
   cặp tự giao; nó là hiệu ứng phân phối thật — khớp với việc chứng minh của
   tác giả cần stochastic dominance chứ không chỉ so sánh từng lớp K.
5. **Hồ sơ local time cạnh có thứ tự ghim chặt đầu mút.** n=14: 16.384 đường
   đi gom thành 1.816 hồ sơ cạnh có thứ tự (tối đa 168 trail/hồ sơ);
   **0 hồ sơ** mơ hồ về `|s_n|` (đầu mút là đỉnh bậc lẻ của đa đồ thị cạnh),
   nhưng 63 hồ sơ mơ hồ về `I` — và cả 63 đều là trail đóng `s_n=0`, nơi điểm
   bắt đầu không đọc được từ hồ sơ. Nếu chỉ giữ đa tập `{m_e}` (135 đa tập)
   thì 109/135 có `I` trải rộng, tối đa trải 10: thứ tự không gian của local
   time cạnh mang gần như toàn bộ thông tin, đa tập thì không.
6. **Local time bị ép phẳng khi phạt tăng.** n=14, phạt đỉnh, r=1→0,25:
   `E|s_n|` 2,93→11,82, khoảng range 5,07→12,39, số đỉnh phân biệt
   6,07→13,39, local time lớn nhất 4,52→1,71, `E[I]` 17,47→1,64 trong khi
   `E[J]` luôn cao hơn `E[I]` (20,86→2,14). Đuôi tại n=20 sắc dần:
   `P(|s_20|≥16)` đi 0,0004 (r=1) → 0,318 (0,5) → 0,9926 (0,1), còn
   `Cov(|s_20|, I)` âm nhất ở r=1 (−21,89) và co về 0 khi r→0.

Giới hạn: chân trời hữu hạn n≤20, chỉ abstract của bài báo được đọc; định
nghĩa phạt của lab tự định nghĩa tường minh như trên, không khẳng định trùng
tham số hoá của tác giả, và không suy ra tốc độ tiệm cận từ ngoại suy hữu hạn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 8 bảng exact, ~10 giây
```

## English summary

Exact finite-horizon lab (pure standard library, `Fraction` arithmetic)
inspired by Yucheng Liu's discrete-time weakly self-avoiding walk on Z
(arXiv:2612.36170, abstract only). All `2^n` paths (n≤20) are enumerated once
and aggregated by four penalty statistics — vertex intersection pairs, edge
intersection pairs, revisits, and immediate backtracks — so every penalty
parameter `r` is evaluated exactly from one census. Findings: finite-horizon
stochastic dominance of `|s_n|` in the penalty holds with zero violations
across the census; only pair-intersection penalties look ballistic, while
backtrack penalisation stays diffusive; the revisit penalty has its
half-speed threshold pinned near `r=1/2` at every horizon; conditional means
given the pair counts are non-monotone, so monotonicity is a genuine
distributional effect; and the ordered edge local-time profile determines
`|s_n|` exactly, with vertex-penalty ambiguity only for closed trails.
