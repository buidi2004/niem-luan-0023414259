# HƯỚNG DẪN XÁC THỰC VÀ BẮT LỖI GEE (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Thành phần:** GEE Python API trong Celery Worker.

## 1. XÁC THỰC (AUTHENTICATION) MÔI TRƯỜNG DOCKER

Agent không được gọi `ee.Authenticate()` (vì nó mở trình duyệt gây kẹt trong Docker). Bắt buộc phải dùng Service Account:

```python
import ee
from google.oauth2 import service_account

def init_gee():
    # Key này đọc từ file secrets gắn qua docker volume hoặc env (mặc định /app/secrets/gee-key.json)
    credentials = service_account.Credentials.from_service_account_file('/app/secrets/gee-key.json')
    scoped_credentials = credentials.with_scopes(['https://www.googleapis.com/auth/earthengine'])
    ee.Initialize(scoped_credentials)
```

## 2. GIỚI HẠN XUẤT ẢNH (EXPORT QUOTAS)

Không dùng lệnh tải trực tiếp (giữ connection) cho ảnh lớn hơn 20MB. Phải viết hàm lấy URL download bằng `ee.Image.getDownloadURL()` rồi dùng `requests.get(..., stream=True)` tải về theo chunk để không bị timeout:

```python
url = composite_image.getDownloadURL({
    'scale': 10,
    'crs': 'EPSG:32648',
    'format': 'GEO_TIFF'
})
# Tải file theo chunk từ URL và lưu ra ổ cứng (/tmp/)
```
