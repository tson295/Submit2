MDVPose Denoising Pipeline

1. Mục tiêu
MDVPose nhận đầu vào là nhiều video từ các camera khác nhau và dự đoán pose 3D theo thời gian. Kết quả ban đầu còn xuất hiện rung lắc giữa các frame, vì vậy cần tích hợp bước khử nhiễu sau khi tạo pose 3D.

2. Phương pháp đã thực hiện
Pipeline được gộp vào một file duy nhất: mdvpose_one_file_pipeline.py.

Các bước chính:
- Đọc dữ liệu pose 3D từ Final_MultiView_3D.npy.
- Xử lý NaN/Inf nếu có bằng nội suy tuyến tính theo thời gian.
- Áp dụng bộ lọc Butterworth low-pass bậc 4.
- Tần số cắt: 8 Hz.
- Sử dụng lọc zero-phase bằng cách lọc tiến và lùi, giúp giảm rung nhưng không làm lệch pha chuyển động.
- Lưu kết quả ra Final_MultiView_3D_denoised.npy.
- Tạo video animation để so sánh trước và sau khử nhiễu.

3. Lý do chọn Butterworth 8 Hz
Butterworth low-pass filter thường được dùng trong xử lý dữ liệu chuyển động người để loại bỏ nhiễu tần số cao. Mức cutoff 8 Hz được chọn theo hướng tham khảo từ các nghiên cứu phân tích chuyển động thể thao, trong đó dữ liệu tọa độ 3D được làm mượt bằng Butterworth low-pass filter.

4. File trong gói nộp
- mdvpose_one_file_pipeline.py: code chính.
- Final_MultiView_3D.npy: pose 3D gốc.
- Final_MultiView_3D_denoised.npy: pose 3D sau khử nhiễu.
- animation_before.mp4: animation trước khử nhiễu.
- animation_after_butterworth_8hz.mp4: animation sau khử nhiễu.
- README.txt: mô tả cách làm.

5. Cách chạy lại
Cài thư viện:
pip install scipy matplotlib

Chạy khử nhiễu:
python mdvpose_one_file_pipeline.py --mode denoise --input_npy Final_MultiView_3D.npy --output_npy Final_MultiView_3D_denoised.npy --fps 30 --cutoff 8 --order 4 --make_animation --animation_out animation_after_butterworth_8hz.mp4

6. Nhận xét kết quả
Sau khi áp dụng bộ lọc Butterworth, chuyển động của skeleton mượt hơn và giảm rung lắc rõ rệt so với kết quả gốc. Tuy nhiên, chưa thể khẳng định đây là tham số tối ưu tuyệt đối vì chưa có ground-truth 3D để đánh giá định lượng. Trong tương lai có thể thử thêm các cutoff như 6 Hz, 10 Hz, 12 Hz để so sánh giữa mức độ làm mượt và khả năng giữ lại chuyển động nhanh.
