from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def segment_face(image, detector):
    # 局部增强对比度，帮助检测阴影中的五官；分割仍使用原图，避免改变颜色。
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    faces = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5,
                                     minSize=(40, 40))
    face_mask = np.zeros(image.shape[:2], np.uint8)
    marked = image.copy()

    for x, y, w, h in faces:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # 在检测框附近处理，限制背景和脖子的影响，也减少计算量。
        left, top = max(0, x - w // 5), max(0, y - h // 5)
        right = min(image.shape[1], x + w + w // 5)
        bottom = min(image.shape[0], y + h + h // 5)
        crop = image[top:bottom, left:right]
        center = (x + w // 2 - left, y + h // 2 - top)
        labels = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)

        # 椭圆只是脸部的大致范围，不是最终轮廓。外圈允许背景，内圈提供人脸样本。
        cv2.ellipse(labels, center, (int(w * .52), int(h * .58)),
                    0, 0, 360, cv2.GC_PR_BGD, -1)
        cv2.ellipse(labels, center, (int(w * .43), int(h * .49)),
                    0, 0, 360, cv2.GC_PR_FGD, -1)
        cv2.ellipse(labels, center, (int(w * .25), int(h * .30)),
                    0, 0, 360, cv2.GC_FGD, -1)
        # 图像边缘留作确定背景，让贴近边界的人脸也能建立背景模型。
        labels[[0, -1], :] = cv2.GC_BGD
        labels[:, [0, -1]] = cv2.GC_BGD
        background = np.zeros((1, 65), np.float64)
        foreground = np.zeros((1, 65), np.float64)
        cv2.grabCut(crop, labels, None, background, foreground, 5,
                    cv2.GC_INIT_WITH_MASK)
        region = np.uint8((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)) * 255

        # 只保留与脸部中心连通的部分，再填补眼镜、眼睛等位置的内部孔洞。
        _, components = cv2.connectedComponents(region)
        label = components[center[1], center[0]]
        region = np.uint8(components == label) * 255 if label else np.zeros_like(region)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region, contours, -1, 255, cv2.FILLED)
        face_mask[top:bottom, left:right] |= region
    return gray, marked, face_mask, len(faces)


def save_image(path, image):
    # 先编码再写入，兼容 Windows 下的中文路径。
    success, encoded = cv2.imencode('.png', image)
    if not success:
        raise OSError(f'无法编码图片：{path}')
    encoded.tofile(path)


def main():
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    images = sorted(p for p in inputs.iterdir()
                    if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    if not images:
        print(f'请先将照片放入 {inputs}，再运行本脚本。')
        return
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if detector.empty():
        raise RuntimeError('无法加载 OpenCV 自带的人脸检测模型。')

    for path in images:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'无法读取图片：{path}')
        gray, marked, mask, count = segment_face(image, detector)
        face = cv2.bitwise_and(image, image, mask=mask)
        out = ROOT / 'results' / path.name
        out.mkdir(parents=True, exist_ok=True)
        save_image(out / 'preprocessed.png', gray)
        save_image(out / 'detected.png', marked)
        save_image(out / 'face_mask.png', mask)
        save_image(out / 'face.png', face)
        comparison = np.hstack((marked, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), face))
        save_image(out / 'comparison.png', comparison)
        print(f'{path.name}：检测到 {count} 张人脸，结果已保存至 {out}')
        if not count:
            print('未检测到人脸，输出空掩膜；可尝试正面、清晰或更高分辨率的照片。')


if __name__ == '__main__':
    main()
