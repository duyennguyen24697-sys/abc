# 📈 Tối ưu hóa Danh mục Đầu tư: RSI + MACD → Top 5 → Minimum Variance

Ứng dụng web tương tác được xây dựng bằng **Streamlit** và **Plotly**, chuyển thể trung thực từ notebook nghiên cứu `RSI_MACD_Top5_MinimumVariance_HOSE_2020_2023.ipynb`.

Ứng dụng thực hiện toàn bộ quy trình định lượng từ dữ liệu giá lịch sử → tính chỉ báo kỹ thuật → lọc & chấm điểm → chọn Top 5 cổ phiếu → tối ưu hóa **Minimum Variance (Ledoit–Wolf shrinkage)** có giới hạn tỷ trọng → tái cân bằng hàng tháng → kiểm định ngoài mẫu (out-of-sample) & đối chứng **Equal Weight** → xuất báo cáo Excel 12 sheet.

> **Lưu ý:** Ứng dụng phục vụ mục đích nghiên cứu học thuật và mô phỏng định lượng, **không phải khuyến nghị đầu tư**.

---

## ✨ Tính năng chính

- **3 chế độ dữ liệu linh hoạt:**
  - Tự động đọc file `HOSE_2020_2023.csv` (100 mã × 1.000 phiên) nếu đặt cùng thư mục với `app.py`.
  - Tải lên file CSV dữ liệu giá bất kỳ (hỗ trợ tùy chọn định dạng ngày và giá điều chỉnh `adj_open`/`adj_close`).
  - Chế độ **Demo** (sinh dữ liệu giả định để kiểm thử kỹ thuật khi chưa có CSV).
- **Hỗ trợ tùy chọn file lịch sử thành viên Universe (`date, ticker`)** nhằm giảm thiểu *survivorship bias*.
- **Đúng quy ước định lượng của notebook:**
  - Wilder **RSI** theo động lượng (mặc định vùng `[50, 80]`).
  - **MACD Histogram** dương và chuẩn hóa theo giá (`Histogram / Close`).
  - Chấm điểm bằng *percentile rank* tương đối giữa các mã đủ điều kiện.
  - **Minimum Variance** dùng ma trận hiệp phương sai **Ledoit–Wolf shrinkage** với ràng buộc cấm bán khống và trần tỷ trọng `max_weight`.
  - Tái cân bằng hàng tháng: tín hiệu tại `Close` ngày cuối tháng `T`, khớp lệnh tại `Open` phiên kế tiếp `T+1`.
  - Xử lý bảo thủ phiên `volume = 0` (hoãn tái cân bằng nếu mã đang giữ không giao dịch; giữ tiền mặt nếu mã mới mua không giao dịch).
  - Giải chính xác phương trình vốn sau phí bằng `scipy.optimize.brentq`.
- **Dashboard trực quan gồm 6 tab:**
  1. **Tổng quan & Hiệu suất:** KPI cards, đường cong vốn (Base 100), Drawdown, bảng so sánh chỉ tiêu và heatmap lợi suất tháng.
  2. **Danh mục & Phân bổ:** Xem chi tiết tỷ trọng từng kỳ tái cân bằng, biểu đồ diễn biến phân bổ theo thời gian và công cụ quy đổi số tiền giả định.
  3. **Grid Search (Training):** Biểu đồ không gian Rủi ro – Lợi suất, boxplot độ nhạy theo từng tham số và bảng xếp hạng toàn bộ cấu hình đã thử.
  4. **Phân tích mã & Tín hiệu:** Biểu đồ tương tác Giá Close, RSI và MACD cho từng mã, kèm bảng sàng lọc tại phiên mới nhất.
  5. **Nhật ký & Giao dịch:** Nhật ký tái cân bằng, nhật ký lệnh, xuất file **Excel 12 sheet** và CSV.
  6. **Kiểm định & Dữ liệu:** Các kiểm định tự động (không rò rỉ tương lai, tiền mặt không âm, tuân thủ trần tỷ trọng, không khớp phiên `volume = 0`) và thống kê chất lượng dữ liệu.

---

## 📁 Cấu trúc thư mục gợi ý khi đưa lên GitHub

```text
your-repo/
├── app.py                   # Mã nguồn ứng dụng Streamlit
├── requirements.txt         # Danh sách thư viện Python
├── README.md                # Tài liệu hướng dẫn này
└── HOSE_2020_2023.csv       # (Khuyến nghị) Dữ liệu mẫu ~7.95 MB để app chạy ngay khi deploy
```

> File `HOSE_2020_2023.csv` có dung lượng ~7.95 MB, hoàn toàn nằm dưới giới hạn 100 MB của GitHub. Nếu không tải kèm CSV, ứng dụng vẫn chạy bình thường nhờ tính năng **Tải lên file CSV giá** và **Chế độ Demo**.

---

## 🚀 Hướng dẫn chạy trên máy cá nhân (Local)

### 1. Cài đặt môi trường & thư viện

Yêu cầu Python **3.10 – 3.12**.

```bash
git clone https://github.com/<ten-tai-khoan>/<ten-repo>.git
cd <ten-repo>

python -m venv .venv
# Trên macOS / Linux:
source .venv/bin/activate
# Trên Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Khởi chạy ứng dụng

```bash
streamlit run app.py
```

Trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`.

---

## ☁️ Hướng dẫn tải lên GitHub & Deploy lên Streamlit Community Cloud

### Bước 1: Tạo repository trên GitHub và tải file lên
1. Đăng nhập GitHub → nhấn **New repository** (chọn chế độ Public hoặc Private).
2. Tải lên các file:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `HOSE_2020_2023.csv` *(tùy chọn nhưng khuyến nghị để app tự hiển thị dữ liệu thật ngay khi mở)*

Hoặc đẩy bằng dòng lệnh Git:
```bash
git init
git add app.py requirements.txt README.md HOSE_2020_2023.csv
git commit -m "Initial Streamlit portfolio optimization app"
git branch -M main
git remote add origin https://github.com/<ten-tai-khoan>/<ten-repo>.git
git push -u origin main
```

### Bước 2: Deploy trên Streamlit Community Cloud
1. Truy cập [https://share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create app** (hoặc **New app**).
3. Chọn:
   - **Repository:** `<ten-tai-khoan>/<ten-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Nhấn **Deploy!** và chờ khoảng 1–3 phút để Streamlit cài đặt thư viện từ `requirements.txt` và khởi chạy.

---

## 📄 Định dạng dữ liệu CSV đầu vào

File CSV giá cần có tối thiểu các cột sau (không phân biệt hoa/thường):

| Cột | Bắt buộc | Mô tả |
| :--- | :---: | :--- |
| `date` | Có | Ngày giao dịch (mặc định `%m/%d/%Y`, có thể đổi trong thanh bên) |
| `ticker` | Có | Mã cổ phiếu |
| `adj_open`, `adj_close` | Có (khi bật giá điều chỉnh) | Giá mở/đóng cửa điều chỉnh |
| `open`, `close` | Có (khi tắt giá điều chỉnh) | Giá mở/đóng cửa chưa điều chỉnh |
| `volume` | Tùy chọn | Khối lượng giao dịch (nếu có sẽ bật kiểm tra `volume = 0`) |

---

## 📊 Kết quả tham chiếu từ Notebook trên `HOSE_2020_2023.csv`

Với cấu hình mặc định của ứng dụng (warm-up 2020, Training `2021-01-04 → 2023-01-31`, Test `2023-02-01 → 2023-12-29`, phí `0.15%`/chiều, 49 cấu hình Grid Search):

- **Bộ tham số tối ưu khóa trên Training:** RSI `14`, MACD `8/21/5`, trọng số RSI `70%` / MACD `30%`, `max_weight = 30%`, `lookback = 63`, Top `5`.
- **Training Min Variance:** Return `265.72%` | Sharpe `2.0291` | MDD `-32.73%`
- **Test Min Variance:** Return `10.21%` | Sharpe `0.5096` | MDD `-22.55%`
- **Test Equal Weight:** Return `1.80%` | Sharpe `0.2174` | MDD `-24.88%`

*(Các chỉ số tham chiếu từ kết quả kiểm thử ghi nhận trong Mục 16 của notebook gốc; khi thay đổi dữ liệu hoặc tham số, ứng dụng sẽ tính toán trực tiếp theo dữ liệu mới.)*

---

## ⚠️ Giới hạn & Tuyên bố miễn trừ

- Mô phỏng số lượng cổ phiếu phân số và giá điều chỉnh; chưa mô phỏng đầy đủ lô chẵn (100 cổ phiếu), bước giá, biên độ trần/sàn, thuế riêng và chu kỳ thanh toán.
- Không có lịch sử thành viên chỉ số thì Universe được lấy từ các mã có dữ liệu trong CSV (có thể chịu *survivorship bias*).
- Mọi kết quả chỉ nhằm phục vụ nghiên cứu, không phải lời khuyên hay khuyến nghị đầu tư tài chính.
