# MATLAB 图像复原实验

从项目根目录运行。水下和雾天图像有独立的脚本入口，也可以用 App Designer 打开 `Final_work.mlapp`。运动模糊部分仍是实验，需要 Image Processing Toolbox。本次改动只涉及脚本，图形界面保留原样。

| 场景 | 示例调用 | 另一张样例 |
| --- | --- | --- |
| 水下 | `water_test('Fish_input.png')` | `Diver_input.png` |
| 雾天 | `fog_work('city_input.png')` | `cityscape_input.png` |
| 运动模糊 | `dynamic_test('ian1.jpg')` | 可使用自己的灰度或 RGB 图像 |

## 运动模糊实验

下面的示例固定随机种子，返回复原图与实际用于维纳反卷积的模糊核。第二个参数设为 `false` 可关闭自动绘图。输入图像的宽、高均需至少 15 像素。

```matlab
rng(7);
[restored, kernel] = dynamic_test('ian1.jpg', false);
figure;
subplot(1, 3, 1); imshow('ian1.jpg'); title('输入');
subplot(1, 3, 2); imshow(restored); title('复原');
subplot(1, 3, 3); imshow(kernel, []); title('实际使用的模糊核');
```

旧实现对同样大小的两幅图使用 `conv2(..., 'valid')`，输出只有一个位置，这会把同一个值加到整个核上。`motion_kernel_gradient.m` 改为用零填充互相关分别求各个位置的更新量，并按通道累加。核保持非负，权重和为 1。

这项修正解决了更新量的空间维度问题。初始估计仍用模糊图自身的梯度拟合，可能偏向中心脉冲核。最终结果还依赖噪声参数、输入图像和随机种子。建议同时检查复原图中的边缘、噪点与核形状。原图像处理报告中的运动模糊部分仅保留作历史记录。

## 回归测试

```matlab
results = runtests('test_motion_kernel.m');
assert(all([results.Passed]));
```

测试包含数值差分、单点偏移、输入尺寸检查，以及灰度和 RGB 合成图的无窗口运行。合成图测试只检查返回尺寸、有限值和核归一化，不评价实际清晰度。

## 水下图像中的两个滤波器

guided_filter滤波器是用于实现引导滤波的滤波器，基于局部线性模型的边缘保持平滑，主要用于消除噪声、增强细节，同时保持边缘的清晰度
输入参数：
I：引导图像（应为彩色RGB图像）
p：需要滤波的输入图像（应为灰度图像/单通道图像）
r：局部窗口半径
eps：正则化参数
步骤解析：
计算局部窗口大小 N：通过 boxfilter(ones(hei, wid), r) 计算每个局部窗口的大小
计算引导图像的均值 mean_I_r, mean_I_g, mean_I_b：使用 boxfilter 计算引导图像每个通道在局部窗口内的均值
计算输入图像的均值 mean_p：使用 boxfilter 计算输入图像在局部窗口内的均值
计算引导图像和输入图像的均值积 mean_Ip_r, mean_Ip_g, mean_Ip_b：使用 boxfilter 计算引导图像每个通道与输入图像的均值积
计算协方差 cov_Ip_r, cov_Ip_g, cov_Ip_b：计算引导图像每个通道与输入图像的协方差
计算引导图像的方差 var_I_rr, var_I_rg, var_I_rb, var_I_gg, var_I_gb, var_I_bb：计算引导图像每个通道的方差和协方差
线性系数计算 a(y, x, :)：通过解方程组计算线性系数
偏置计算 b：根据线性系数和均值计算偏置
输出图像 q：通过线性系数和偏置计算输出图像


box_filter滤波器是一个简单线性滤波器，用于实现盒滤波，计算局部窗口内的均值
输入参数：

imSrc：需要滤波的输入图像。
r：局部窗口半径。
步骤解析：

累积和计算（Y轴）：首先在Y轴上计算累积和 imCum
差分计算（Y轴）：通过累积和计算局部窗口内的和 imDst
累积和计算（X轴）：然后在X轴上计算累积和 imCum
差分计算（X轴）：通过累积和计算局部窗口内的和 imDst
