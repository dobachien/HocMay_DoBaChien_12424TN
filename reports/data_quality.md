# Chất lượng dữ liệu
- Số dòng thô: 48842
- Dòng trùng đã loại: 52
- Giá trị thiếu (?): {'workclass': 2795, 'occupation': 2805, 'native_country': 856}
- Tỷ lệ >50K: 23.94%
- Không dùng: fnlwgt (trọng số điều tra), education (trùng education_num)
- Ngoại lệ được giữ lại (xem bảng)

```
           age     fnlwgt  education_num  capital_gain  capital_loss  hours_per_week
count  48842.0    48842.0        48842.0       48842.0       48842.0         48842.0
mean      38.6   189664.1           10.1        1079.1          87.5            40.4
std       13.7   105604.0            2.6        7452.0         403.0            12.4
min       17.0    12285.0            1.0           0.0           0.0             1.0
25%       28.0   117550.5            9.0           0.0           0.0            40.0
50%       37.0   178144.5           10.0           0.0           0.0            40.0
75%       48.0   237642.0           12.0           0.0           0.0            45.0
max       90.0  1490400.0           16.0       99999.0        4356.0            99.0
```
