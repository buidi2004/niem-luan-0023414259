# Hướng dẫn Tự Huấn luyện AI VQG Tràm Chim (Dành cho người mới)

Tài liệu này hướng dẫn từng bước cách **vẽ mẫu trực tiếp trên WebGIS** (`Mini QGIS`), **kiểm tra chất lượng mẫu** và **huấn luyện mô hình AI U-Net** trên máy Linux dùng GPU **GTX 1650 (4GB VRAM)** mà **không cần viết dòng lệnh** và không cần kiến thức chuyên sâu về Viễn thám hay Deep Learning.

---

## 1. Tóm tắt quy trình 3 bước trên WebGIS

Mở terminal ở thư mục dự án chạy `./run.sh` (menu bấm số từ 1 đến 10 để bật hệ thống, xem GPU/VRAM, train nhanh, hoàn nguyên hoặc chạy kiểm thử), rồi mở trình duyệt tại `http://localhost:5173` và chuyển sang tab **`Mini QGIS`** (bên cạnh tab **`Phân tích AI`**). Phía trên cùng của bảng **`Mini QGIS`** có thanh theo dõi **`1. Vẽ mẫu` → `2. Ép Mask` → `3. Train AI`**. Bạn chỉ cần làm đúng 3 bước sau:

1. **`1. Vẽ mẫu`**: Giữ nền **`B8-B4-B3 (Chuẩn)`**, chọn từng loại thảm thực vật (`1..7`) và khoanh **3–10 vùng lõi rõ ràng cho mỗi lớp** xuất hiện trong khu vực bạn cần phân tích.
2. **`2. Ép Mask`**: Bấm **`Lưu & Ép Mask AI`** để hệ thống tự sửa hình tự cắt, lọc rác `< 400 m²` (trừ lớp 7), tạo `mask_2025.tif` và cắt các ô huấn luyện `256×256` kèm **Bảng thống kê Pixel trước Train**.
3. **`3. Train AI`**: Kiểm tra bảng thống kê không có lớp nào bị chữ vàng/thiếu hẳn → giữ mặc định **`ResNet34 (Khuyên dùng)`** + **`15 ep`** → bấm **`Huấn luyện U-Net`** và chờ thanh tiến trình đạt `100%`.

---

## 2. Cách nhìn màu vệ tinh `B8-B4-B3` để không gán nhầm lớp

Khi mới mở **`Mini QGIS`**, hệ thống tự bật lớp ảnh màu giả cận hồng ngoại **`B8-B4-B3 (Chuẩn)`**. Đừng lo nếu ban đầu thấy cây cối có màu đỏ — đây là tiêu chuẩn viễn thám giúp tách bạch **nước – cỏ – rừng tràm** chính xác hơn gấp nhiều lần so với ảnh màu thật RGB:

| Mã lớp | Tên lớp phủ | Màu trên nền `B8-B4-B3` (Chuẩn) | Màu khi giữ phím `R` (RGB thật) | Công cụ vẽ nhanh nhất | Mẹo phân biệt chống nhầm |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Rừng tràm** | Đỏ thẫm / nâu tía, bề mặt **nhám, sần cục** | Xanh lục đậm, tán rậm | `Kéo ô` hoặc `Tự do` | Nhám và sẫm hơn hẳn lớp Cỏ (2) dù cùng tông đỏ |
| **2** | **Cỏ / Lúa ma - Cỏ ống** | Đỏ tươi / hồng sáng, bề mặt **mịn, đều** | Xanh lá sáng đến hơi úa vàng | `Kéo ô` / `Đũa thần` | Đỏ sáng mịn như thảm nhung, không có vân tán cây |
| **3** | **Đồng cỏ năng** | Nâu cam / xám đỏ / vàng xỉn loang lổ | Xanh xỉn hoặc nâu khô trên nền ẩm | `Tự do` / `Đũa thần` | Sắc độ xỉn hơn Cỏ ống (2), thường nằm vùng trũng ẩm |
| **4** | **Sen / Súng / Thủy sinh** | Hồng cam sáng nằm loang trên nền đen/xanh sẫm | Xanh nhạt hoặc chấm hoa nổi trên mặt đầm | `Tự do` / `Đỉnh` | Nổi giữa đầm nước (5), không liền thảm như cỏ bờ (2) |
| **5** | **Mặt nước** | **Đen thui hoặc xanh lam đặc kịt**, rất sắc cạnh | Xanh rêu đậm hoặc nâu đục | `Kéo ô` / `Đũa thần` | Nước hấp thụ tia hồng ngoại nên luôn tối sẫm trên B8-B4-B3 |
| **6** | **Đất trống / Đất cháy** | Xám trắng, xanh lơ nhạt, tím nhạt hoặc đen tro cháy | Trắng xám, vàng đất hoặc đen than | `Kéo ô` / `Tự do` | Không có sắc đỏ diệp lục; nếu nghi đất hay nhà hãy giữ **`R`** |
| **7** | **Đê / Kênh / Công trình** | Vệt thẳng sáng (đê/đường) hoặc vệt thẳng đen/xanh kịt (kênh) | Đường đất trắng xám / mương nước dài | **`Đường`** (`line`) | Chạy thẳng tắp cắt qua các lô; dùng tool **`Đường`** thay vì vẽ ô |

> **Mẹo cực nhàn khi phân vân màu**: Chọn công cụ **`Soi phổ ?`** rồi click thẳng vào vùng đang nghi ngờ trên bản đồ — hệ thống tự đọc chỉ số thực tế (`NDVI`, `MNDWI`, `B3`, `B4`, `B8`, `B11`) và hiện biểu đồ 4 kênh cùng **Top 3 lớp phù hợp nhất**, bạn chỉ cần bấm chọn gợi ý để áp dụng.

---

## 3. Chọn công cụ vẽ nào cho nhanh & ít thao tác nhất?

### Hàng công cụ chính
- **`Kéo ô` (`rect`)**: Nhanh nhất cho mảng vuông/chữ nhật lớn (lõi rừng tràm, mặt hồ, ô cỏ). Chỉ cần giữ chuột kéo 1 đường chéo.
- **`Tự do` (`lasso`)**: Giữ chuột vẽ bo quanh vùng cong tự nhiên, thả chuột tự khép kín.
- **`Đỉnh` (`poly`)**: Click từng góc để ôm sát ranh giới phức tạp; click lại gần điểm đầu **hoặc bấm `Space` / `Enter`** để tự khép kín.
- **`Đường` (`line`)**: Dành riêng cho lớp **7 (Đê / Kênh / Công trình)** dạng dải mảnh; chỉ cần click vài điểm dọc tim kênh/đê rồi chốt bằng `Space`/`Enter`, backend tự mở rộng (buffer) từ `5 m` đến `20 m` không bao giờ bị lọc nhầm vì diện tích nhỏ.
- **`Đũa thần` (`wand`)**: Click 1 điểm, AI tự lan tỏa tách nguyên vùng cùng màu.
- **`Sửa đỉnh` (`edit`)**: Click vào bất kỳ đa giác nào trên bản đồ (hoặc bấm trực tiếp vào dòng trong danh sách bên trái) để hiện thanh chỉnh nhanh ngay trên bản đồ (kéo từng đỉnh trắng, đổi lớp, nhân bản, hoặc **Thu lõi `-10m`**).

### Các nút hỗ trợ tự động cho người mới
- **`Phủ AI khung nhìn`** / **`Chạm mồi màu (K-Means)`**: Nếu lười vẽ tay từ con số 0, bấm **`Phủ AI khung nhìn`** để AI phác thảo trước toàn bộ màn hình hiện tại, sau đó bạn chỉ việc click xóa/sửa những ô AI đoán sai — tiết kiệm 70–80% thời gian vẽ tay.
- **`Soi AI 10m`** & **`Vùng bối rối` (Active Learning)**:
  - Bật **`Vùng bối rối`** sau khi đã có mô hình chạy thử: bản đồ sẽ tô cam/đỏ **đúng những ranh giới AI đang lúng túng nhất** và liệt kê 5 nút **`Điểm #1..#5`**.
  - Bấm lần lượt **`Điểm #1` → `Điểm #5`** để bản đồ tự bay tới đúng chỗ khó, rồi giữ phím **`R`** kiểm tra RGB và khoanh thêm mẫu ở các điểm đó. Đây là cách tăng độ chính xác nhanh nhất mà không cần vẽ tràn lan.
- **Nút `Nhân bản ⧉` & `Thu lõi -10m`**:
  - Sau khi vẽ 1 ô chuẩn, bấm **`⧉`** để nhân đôi hình dạng rồi dùng phím mũi tên (`← → ↑ ↓`) đẩy sang khu bên cạnh (`10 m/nhấn`, giữ `Shift` đẩy `50 m`).
  - Nếu lỡ khoanh sát mép đường hoặc ranh cỏ–tràm, bấm **`Thu lõi -10m`** (hoặc biểu tượng `⊙` cạnh đa giác) để thu gọn đường biên vào sâu bên trong vùng thuần nhất `10 m`.

---

## 4. Phím tắt giúp gán nhãn tốc độ cao

| Phím | Tác dụng |
| :---: | :--- |
| **`1` – `7`** | Đổi ngay sang lớp phủ 1..7 (hoặc đổi lớp của đa giác đang chọn) |
| **Giữ `R`** | Soi nhanh ảnh màu thật RGB, **nhả tay lập tức quay về `B8-B4-B3`** |
| **Giữ `Space` + Kéo chuột** | Kéo di chuyển bản đồ bất kỳ lúc nào mà **không mất công cụ / nét đang vẽ dở** (có thể dùng **Chuột phải + Kéo**) |
| **`Space` / `Enter` (bấm nhanh)** | Khép kín ngay đa giác **`Đỉnh`** hoặc chốt tuyến **`Đường`** |
| **`H`** | Bật / tắt nhanh lớp nhãn vừa vẽ để soi từng pixel gốc |
| **`Z` hoặc `Ctrl + Z`** | Hoàn tác điểm vừa chấm hoặc thao tác sửa vừa làm |
| **`Delete` / `Backspace`** | Xóa hình đang chọn |
| **`← → ↑ ↓`** | Dịch chuyển đa giác đang chọn `10 m` (giữ **`Shift`** dịch `50 m`) |
| **`Esc`** | Tạm dừng chế độ vẽ để xem/kéo bản đồ tự do |

---

## 5. Quy tắc vàng để mẫu vẽ giúp AI đạt độ chính xác cao

1. **Chỉ khoanh phần LÕI thuần nhất ("rõ như ban ngày")**: Tránh cố vẽ sát mép chuyển tiếp giữa 2 loại cây (nơi 1 pixel `10m×10m` trộn cả tràm và cỏ). Khi phân vân đường biên, hãy chừa lùi vào trong hoặc bấm **`Thu lõi -10m`**.
2. **Mỗi đa giác ≥ `400 m²` (tối thiểu ~4 pixel `10m×10m`)**: Ngoại trừ lớp **`7`** dạng dải mảnh dùng tool `Đường`, mọi vùng nhỏ hơn `400 m²` sẽ bị bộ lọc làm sạch loại bỏ khi bấm **`Lưu & Ép Mask AI`** để tránh pixel nhiễu.
3. **Chuẩn hóa dữ liệu 1 bấm (`✨ Chuẩn hóa & Lọc sạch`) & lọc danh sách thông minh**:
   - Nếu hai đa giác **khác lớp** đè lên nhau, hệ thống khoanh viền **đỏ nét đứt** và hiện nút **`✨ Tự cắt chồng lấn`** ngay trong cảnh báo.
   - Bấm **`✨ Chuẩn hóa & Lọc sạch`** để hệ thống tự động: chuẩn hóa tọa độ 2D (`EPSG:4326`), sửa hình tự cắt, cắt bỏ phần chồng lấn theo thứ tự ưu tiên lớp phủ, gộp hình trùng lặp, lọc vùng ngoài biên VQG và rác `< 400 m²` (vẫn hoàn tác được bằng phím **`Z`**).
   - Khi có nhiều hình (hoặc vừa **`Nạp JSON`** từ QGIS với các cột `class` / `label` / tên lớp tiếng Việt), dùng thanh lọc **Trạng thái (`Tất cả` / `⚠ Cần sửa` / `Mồi AI` / `Vẽ tay`)** kết hợp **Bộ lọc theo Lớp (`1..7`)** để rà soát hoặc xóa gọn từng nhóm.
4. **Cân bằng mẫu giữa các lớp trước khi bấm Train**:
   - Sau khi bấm **`Lưu & Ép Mask AI`**, nhìn xuống bảng **`Thống kê Pixel trước Train`**.
   - Nếu thấy tên lớp nào chuyển **màu vàng** (quá ít pixel `< 400 px` hoặc `< 2%` tổng mẫu), chỉ cần **bấm thẳng vào dòng tên lớp đó ngay trong bảng thống kê** để chọn lớp rồi vẽ thêm 2–3 vùng mẫu trên bản đồ, sau đó bấm **`Lưu & Ép Mask AI`** lại.
   - Hệ thống cũng tự động bật **Class Weights + Oversampling lớp hiếm** khi huấn luyện để bảo vệ lớp ít mẫu.

---

## 6. Chọn thông số Huấn luyện & Theo dõi sau Train (GTX 1650 4GB)

| Thiết lập | Gợi ý cho người mới | Khi nào nên đổi? |
| :--- | :--- | :--- |
| **Backbone** | **`ResNet34 (Khuyên dùng)`** | Chọn **`EfficientNet-B0 (Nhẹ)`** nếu muốn thử kiến trúc gọn nhẹ hơn (lưu ý khi đổi sang backbone mới hệ thống tự khởi tạo train lại từ đầu bằng `lr = 1.5e-3`). |
| **Số Epoch** | **`15 ep`** | Dùng **`10 ep`** khi chỉ sửa nhỏ vài vùng mẫu; dùng **`30 ep`** khi mới bổ sung dữ liệu lớn cho nhiều lớp. |

### Theo dõi quá trình chạy trực tiếp
- **Biểu đồ 2 đường (`Val Loss` cam & `Val mIoU` xanh lá)**:
  - Bình thường đường cam đi xuống, đường xanh đi lên.
  - Hệ thống luôn giữ checkpoint đạt **`Best val_mIoU`** cao nhất (không lưu bản tệ hơn ở các epoch cuối) và bật **Early Stopping** (tự dừng sớm nếu `5` epoch liên tiếp không tăng thêm độ chính xác).
- **Nút `Dừng khẩn cấp`**: Nếu cần dừng gấp giữa chừng, bấm **`Dừng khẩn cấp`** — Worker vẫn hoàn tất bước an toàn, giữ lại trọng số `Best` tốt nhất đã đạt được và tự xuất sang file **ONNX** để suy luận nhanh/nhẹ VRAM.
- **Bảng `IoU từng lớp (1..7)` sau khi train**:
  - Lớp có thanh **xanh (`>= 75%`)**: AI nhận diện rất tốt.
  - Lớp có thanh **đỏ (`< 55%`)**: đang yếu. **Bấm thẳng vào thanh lớp đỏ đó**, vẽ thêm 3–5 vùng lõi rõ nét + 2–3 vùng quanh **`Vùng bối rối`**, rồi bấm **`Lưu & Ép Mask AI`** và train thêm `10 ep`.
- **Nút `↺ Hoàn nguyên model cũ`**: Nếu lần huấn luyện mới làm điểm `mIoU` thấp hơn bản trước hoặc kết quả **`Soi AI 10m`** xấu đi, bấm **`↺ Hoàn nguyên model cũ`** để khôi phục lập tức bộ file sao lưu `.bak` (`.pt`, `.onnx`, `.metrics.json`) chỉ trong 1 giây.

---

## 7. Kiểm tra kết quả & Xuất sang QGIS sau khi Train xong

1. Mở **`Soi AI 10m`** ngay trong **`Mini QGIS`** để xem mô hình mới dự đoán trực tiếp ở độ phân giải `10 m` ngay tại khung hình hiện tại.
2. Sang tab **`Phân tích AI`**: chọn khoảng thời gian (`Mùa khô 2025` / `Mùa lũ 2024`...) → bấm **`Soi cảnh S2/S1`** để kiểm tra số cảnh vệ tinh khả dụng → bấm **`Phân tích vùng đã chọn`**.
3. Sau khi phân tích xong, bấm **`Tải gói QGIS (.zip)`** để tải về trọn bộ `density.geojson`, `classification.tif`, `composite.tif`, `classification_preview.png` và file định kiểu **`classification.qml`** (mở `classification.tif` trong QGIS Desktop sẽ tự lên đúng 7 màu chuẩn).

---

## 8. Hỏi nhanh – Đáp gọn khi gặp sự cố (FAQ)

- **Vì sao vừa vẽ xong nhiều ô mới mà bấm Train thấy số patch không đổi?**
  → Kiểm tra bước **`2. Ép Mask`**: nút **`Lưu & Ép Mask AI *`** (có dấu `*`) nghĩa là có nhãn mới chưa được ghi xuống đĩa. Hãy bấm **`Lưu & Ép Mask AI`** trước (hoặc hệ thống cũng sẽ tự động ép Mask hộ bạn ngay lúc bấm `Huấn luyện U-Net`).
- **Vì sao vẽ 1 ô nhỏ xong bấm `Lưu & Ép Mask AI` lại thấy biến mất / bị báo lọc?**
  → Hệ thống tự lọc mọi đa giác thường có diện tích `< 400 m²` để tránh pixel nhiễu lẫn ranh giới. Nếu là kênh/rạch/đê hẹp, hãy chuyển sang công cụ **`Đường`** (`7: Đê / Kênh / Công trình`).
- **Máy GTX 1650 (4GB VRAM) báo tràn bộ nhớ hoặc chậm khi train?**
  → Worker đã cấu hình sẵn `batch_size = 4`, tích lũy gradient `accum_steps = 2` và chạy mixed precision `FP16 + ONNX`. Nếu vẫn bị nặng VRAM, hãy tắt bớt tab trình duyệt 3D/phần mềm đồ họa khác trên máy trước khi bấm Train.
- **Nhãn vẽ lỡ tay bấm xóa nhầm thì sao?**
  → Bấm phím **`Z`** hoặc **`Ctrl + Z`** hoặc nút **`↺ Undo`** để khôi phục lại ngay. Nếu đã lỡ train ra model kém hơn, bấm **`↺ Hoàn nguyên model cũ`**.
