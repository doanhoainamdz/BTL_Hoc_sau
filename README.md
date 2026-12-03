# Tiny ImageNet · Residual, augmentation và regularization

Thực nghiệm phân loại 200 lớp bằng StudyCNN huấn luyện từ đầu. Bộ mã khảo sát 15 cấu hình ở ba seed 17, 29 và 43. Mỗi lượt chạy 40 epoch. Tập train có 90.000 ảnh, tập dev có 10.000 ảnh và tập heldout có 10.000 ảnh lấy từ official validation. Checkpoint dùng để chấm heldout được chọn bằng dev.

## Chạy notebook phân tích

Từ thư mục chứa README, cài môi trường Python 3.12 hoặc 3.13 rồi mở notebook.

```bash
python -m pip install -r requirements.txt
jupyter lab TinyImageNet_45_Luot.ipynb
```

Notebook đã lưu đầu ra. Chọn **Run All** để tính lại các bảng và hình từ `data/` trên CPU. Kết quả mới được ghi vào `outputs/`. Đường dẫn đầu vào tương đối với thư mục dự án.

| Đường dẫn | Nội dung |
|---|---|
| `TinyImageNet_45_Luot.ipynb` | Q1 về hội tụ, Q2 về augmentation và regularization, ablation, phân tích lỗi |
| `training/` | 15 notebook huấn luyện với phần mô tả rút gọn và đầu ra đã lưu. Thiết lập thực thi là Kaggle 2 × T4 |
| `data/runs_recorded.csv` | Top-1, Top-5 và epoch checkpoint của từng lượt |
| `data/epoch_logs_recorded.csv` | 1.791 log epoch đọc được từ đầu ra notebook |
| `data/figures_goc/` | Đường cong Q1 của 18 lượt và hình lỗi từ A_REG, seed 17 |
| `outputs/tables/` | Bảng tổng hợp, hiệu số theo seed, các mốc Q1, xếp hạng cặp nhầm và phân tích lỗi |
| `outputs/figures/` | Biểu đồ do notebook tổng hợp vẽ lại |

Có thể tái tạo dữ liệu đã trích xuất bằng `python extract_evidence.py`. Mã kiểm tra đủ 45 lượt, đối chiếu thiết lập giữa 15 tệp và ghi checksum từng notebook.

## Q1 khi có gói kết quả gốc

Bảng `q1_final_train_ce.csv` có chỗ cho CE nhãn cứng trên toàn bộ 90.000 ảnh train sạch tại epoch 40. Có thể đưa các ZIP kết quả thu được từ Kaggle vào thư mục `raw/` hoặc khai báo đường dẫn trong biến `RAW_PATHS` của notebook. Chạy lại phần phân tích để đối chiếu `protocol.json`, `split_manifest.json` và `runs/<model>_seed<seed>/result.json`. Có thể nhập từng cặp hoặc trọn bộ. Mã đọc thêm `history.csv` khi có. Cột `all_seeds_available` xác nhận cặp nào đủ ba seed.

Các ô CE đang để trống vì giá trị này nằm trong `result.json` của lượt chạy. Các đường CE train probe và gradient đã lưu được xem trong `data/figures_goc/`. Chín dòng vắng trong stdout được liệt kê ở `outputs/tables/epoch_logs_missing.csv`. Các lượt tương ứng vẫn có xác nhận hoàn thành 40 epoch trong notebook gốc.

Chỉ số bổ sung `q1_probe_first_observed_epoch.csv` ghi epoch đầu tiên quan sát được đạt ngưỡng 80% Top-1 trên train probe, ghép Plain–Residual theo seed.

## Xếp hạng cặp nhãn nhầm

- `top5_confusions_submatrix_15_a_reg_seed17.csv` lấy các số đếm từ ma trận màu đã lưu của A_REG, seed 17. Phạm vi là các cặp có cả hai nhãn trong 15 lớp recall thấp. CSV xếp hạng đầy đủ kèm theo ghi cả các cặp đồng hạng.
- Để xuất top 5 trên toàn bộ 200 lớp, đặt ZIP Kaggle gốc **A_REG** vào `raw/`. Notebook cần `protocol.json`, `split_manifest.json` và `result.json` cùng `heldout_predictions.npz` của ít nhất một seed A_REG. Bảng theo seed và bảng gộp số lượt nhầm đi kèm cột xác nhận phạm vi các seed đã đọc.

Khi đưa dự án lên GitHub, giữ cấu trúc thư mục như trong ZIP để notebook tìm được dữ liệu và mô-đun Python.
