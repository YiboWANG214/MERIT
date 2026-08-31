import matplotlib.pyplot as plt

# 你的数据
k_values = [1, 2, 3, 4, 5]
# after-RL (蓝色线)
# y1 = [28.9, 33.88, 36.73, 38.77, 40.33]
y1 = [16.77, 21.12, 23.72, 25.63, 27.17]
# before-RL (灰色线)
# y2 = [28.67, 33.52, 36.35, 38.3, 39.83]
y2 = [16.67, 20.47, 22.57, 24, 25.17]

# 设置画布风格
fig, ax = plt.subplots(figsize=(8, 6))

# 画线
ax.plot(k_values, y1, marker='o', label='after-RL (+ entropy)', color='#4a86e8', linewidth=2)
ax.plot(k_values, y2, marker='s', label='before-RL', color='#999999', linewidth=2)

# 添加箭头和百分比标注
for i, k in enumerate(k_values):
    diff = y1[i] - y2[i]
    # 只在差值明显时画箭头（或者你可以选择全部画）
    if diff > 0:
        # 画箭头 (从下往上)
        ax.annotate('', xy=(k, y1[i]), xytext=(k, y2[i]),
                    arrowprops=dict(arrowstyle='->', linestyle='--', color='#4a86e8'))
        # 写数值
        ax.text(k + 0.1, (y1[i] + y2[i])/2, f'+{diff:.2f}%', 
                fontsize=9, color='#0f4c81', va='center')

# 设置标签
ax.set_xlabel('k (Number of Samples)', fontsize=12, fontweight='bold')
ax.set_ylabel('Pass@k (%)', fontsize=12, fontweight='bold')
ax.set_xticks(k_values)
ax.set_title("Phase 2: Pass@k Performance", fontsize=16, fontweight='bold', pad=20)
ax.legend()
ax.grid(True, linestyle='--', alpha=0.3)

# 显示图表
plt.tight_layout()
plt.savefig('result_plot_phase2.png', dpi=300, bbox_inches='tight')
plt.show()