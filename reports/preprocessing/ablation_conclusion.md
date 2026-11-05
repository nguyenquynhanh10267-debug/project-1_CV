# Kết luận ablation

Biến thể đạt Macro-F1 cao nhất trên validation là **Gaussian Blur** (Macro-F1=0.7355, Accuracy=0.9104). So với không xử lý, Macro-F1 thay đổi +0.0058. Chỉ nên đưa biến thể này vào pipeline chính thức nếu lợi ích lặp lại được trên nhiều seed và test set độc lập; nếu chênh lệch nhỏ, giữ ảnh gốc để tránh làm mất chi tiết/đổi phân bố màu.
