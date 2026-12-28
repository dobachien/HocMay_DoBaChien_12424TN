"""Tải bộ dữ liệu Adult vào data/raw/adult.csv và kiểm tra checksum."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"
PATH = Path(__file__).parent / "data" / "raw" / "adult.csv"

if not PATH.exists():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Đang tải dữ liệu...")
    urllib.request.urlretrieve(URL, PATH)

if hashlib.sha256(PATH.read_bytes()).hexdigest() != SHA256:
    raise SystemExit("Sai checksum. Hãy xóa data/raw/adult.csv rồi tải lại.")
print("Dữ liệu sẵn sàng:", PATH)
