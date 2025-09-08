import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline

# 原始数据
x = np.array([250, 500, 750, 1000, 1250, 1500, 1750, 2000])
y_train = np.array([2.6, 0.9, 0.49, 0.45, 0.38, 0.3, 0.32, 0.3])
y_test = np.array([2.4, 1.1, 0.8, 0.75, 0.81, 0.79, 0.78, 0.76])
y_verify = np.array([2.2, 1.2, 0.7, 0.72, 0.71, 0.7, 0.72, 0.71])

# 构建新的 x 值用于平滑曲线
x_smooth = np.linspace(x.min(), x.max(), 300)

# 平滑每一条曲线
def smooth_line(x, y):
    return make_interp_spline(x, y, k=3)(x_smooth)

y_train_smooth = smooth_line(x, y_train)
y_test_smooth = smooth_line(x, y_test)
y_verify_smooth = smooth_line(x, y_verify)

# 绘图
plt.figure(figsize=(8, 5))
plt.plot(x_smooth, y_train_smooth, label="Train Loss", color="blue")
plt.plot(x_smooth, y_test_smooth, label="Test Loss", color="orange")
plt.plot(x_smooth, y_verify_smooth, label="Verify Loss", color="green")

# 设置标题与标签
plt.title("Loss Curves", fontsize=16, weight='bold')
plt.xlabel("Step", fontsize=12)
plt.ylabel("Loss", fontsize=12)

# 关闭横线和竖线
plt.grid(False)

# 图例
plt.legend()

# 美化边框
plt.tight_layout()
plt.show()
