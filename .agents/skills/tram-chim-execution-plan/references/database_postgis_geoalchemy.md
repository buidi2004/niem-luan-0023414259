# HƯỚNG DẪN DATABASE KHÔNG GIAN (CHO AI AGENT)

**Dự án:** NLCNPM23CS-28  
**Công nghệ:** PostgreSQL + PostGIS extension + SQLAlchemy + GeoAlchemy2.

## 1. THIẾT KẾ SCHEMA

Agent tạo bảng `aoi_queries` (và `tasks`) để lưu lịch sử người dùng vẽ ranh giới trên web.
* **Ràng buộc Không gian:** Cột `geom` phải sử dụng kiểu `Geometry('POLYGON', srid=4326)` (lưu trữ theo chuẩn WGS84 để WebGIS dễ vẽ).
* **Model SQLAlchemy:**

```python
from sqlalchemy import Column, Integer, String
from geoalchemy2 import Geometry
from database import Base

class AOIQuery(Base):
    __tablename__ = "aoi_queries"
    id = Column(Integer, primary_key=True, index=True)
    task_id = Column(String, unique=True, index=True)
    status = Column(String)  # PENDING, PROCESSING, SUCCESS, FAILED
    # Dùng SRID 4326 cho Web, hệ thống tự parse sang 32648 khi tính toán AI
    geom = Column(Geometry("POLYGON", srid=4326))
```
