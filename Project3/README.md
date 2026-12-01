将照片放入 `inputs`，在仓库根目录运行：

```powershell
.\Project3\.venv\Scripts\python.exe -m pip install -r Project3/requirements.txt
.\Project3\.venv\Scripts\python.exe Project3/main.py
```

当前方法先用 CLAHE 增强灰度图的局部对比度，再通过 OpenCV 自带的 Haar 级联模型定位人脸。这个模型利用学习到的人脸特征进行筛选，不需要自行提供模板照片，也不依赖固定肤色阈值，所以灰度照片也能处理。

每个检测框内，用椭圆位置先验标注确定前景、可能前景和背景，再用 GrabCut 根据原图的颜色分布及相邻像素关系细化边界。最后保留与脸部中心连通的区域，并填补内部孔洞以保留眼睛、嘴巴和眼镜。支持合并多个检测到的人脸。

结果保存在 `results/原文件名/`：

- `preprocessed.png`：供人脸检测使用的对比度增强灰度图。
- `detected.png`：原图上的人脸检测框。
- `face_mask.png`：最终二值掩膜。
- `face.png`：黑色背景的人脸提取结果。
- `comparison.png`：从左到右为检测框、掩膜、提取结果。

在现有 `a.face.jpg` 和 `OIP.jpg` 上各检测到一张人脸，已检查输出图；彩色样例中的木墙和脖子被排除，灰度样例也能分割。没有人工标注，未计算精度指标。遮挡、侧脸、低分辨率和强阴影可能造成漏检或边缘缺口；椭圆先验也可能裁掉偏离检测框的部分，不保证完整头发或精确轮廓。未检测到人脸时明确提示并输出空掩膜，不再把最大的肤色区域当作人脸。

依赖限定为 OpenCV 4，因为当前 OpenCV 5 环境不提供本脚本需要的 CascadeClassifier 接口。代码中注释解释了各步骤的作用，输入和输出路径均以脚本目录为基准。
