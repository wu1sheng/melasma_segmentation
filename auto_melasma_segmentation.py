import cv2
import numpy as np


def segment_melasma_with_params(image_path='your_face_patch.jpg'):
    """
    加载图像，应用预设参数进行黄褐斑分割，并在图像上绘制轮廓和中心点。

    参数:
        image_path (str): 输入图像的文件路径。
    """
    print(f"--- 1. 加载图像：{image_path} ---")
    try:
        original_bgr = cv2.imread(image_path)
        if original_bgr is None:
            raise FileNotFoundError(f"错误：未找到图像文件：{image_path}")
        print("原始图像已加载。")

    except Exception as e:
        print(f"加载图像时发生错误：{e}")

    cv2.imshow('Original Image', original_bgr)
    cv2.waitKey(1)

    # --- 2. 高斯滤波去噪 ---
    print("\n--- 2. 进行高斯滤波去噪 ---")
    # 根据你调参时的设置，使用相同的 ksize
    gaussian_ksize = (9, 9)
    denoised_image = cv2.GaussianBlur(original_bgr, gaussian_ksize, 0)
    print(f"已应用高斯滤波 (ksize={gaussian_ksize})。")
    cv2.imshow(f'Denoised Image (Gaussian ksize={gaussian_ksize})', denoised_image)
    cv2.waitKey(1)

    # --- 3. 颜色阈值分割 (使用YCrCb空间和你的最佳参数) ---
    print("\n--- 3. 基于 YCrCb 颜色阈值进行分割 ---")
    # 使用你调试出的最佳 YCrCb 参数
    y_min, y_max = 127, 177
    cr_min, cr_max = 155, 174
    cb_min, cb_max = 86, 111

    # 定义颜色范围
    lower_ycrcb = np.array([y_min, cr_min, cb_min])
    upper_ycrcb = np.array([y_max, cr_max, cb_max])

    # 转换为 YCrCb 颜色空间
    ycrcb_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2YCrCb)

    # 创建二值掩膜
    color_mask = cv2.inRange(ycrcb_image, lower_ycrcb, upper_ycrcb)
    print(f"已应用 YCrCb 颜色阈值: Y[{y_min},{y_max}], Cr[{cr_min},{cr_max}], Cb[{cb_min},{cb_max}]")
    cv2.imshow('Color Threshold Mask', color_mask)
    cv2.waitKey(1)

    # --- 4. 形态学处理 ---
    print("\n--- 4. 应用形态学处理 ---")
    # 使用你调试出的最佳形态学核大小
    morph_open_actual_ksize = 0  # (Slider Value: 1 -> Actual ksize: 2*1+1 = 3)
    morph_close_actual_ksize = 1  # (Slider Value: 0 -> Actual ksize: 2*0+1 = 1)

    opening_kernel = np.ones((morph_open_actual_ksize, morph_open_actual_ksize), np.uint8)
    closing_kernel = np.ones((morph_close_actual_ksize, morph_close_actual_ksize), np.uint8)

    # 开运算：去除小噪声
    morphed_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, opening_kernel)
    # 闭运算：连接区域，填充孔洞
    morphed_mask = cv2.morphologyEx(morphed_mask, cv2.MORPH_CLOSE, closing_kernel)
    print(f"已应用开运算 (ksize={morph_open_actual_ksize}) 和闭运算 (ksize={morph_close_actual_ksize})。")
    cv2.imshow('Morphed Mask', morphed_mask)
    cv2.waitKey(1)

    # --- 5. 查找、筛选轮廓并标注中心点 ---
    print("\n--- 5. 查找并标注黄褐斑轮廓和中心点 ---")
    contours, _ = cv2.findContours(morphed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 复制原始图像用于绘制，避免修改原图
    image_with_melasma = original_bgr.copy()

    # 使用你调试出的最佳面积筛选参数
    min_area_threshold = 5
    max_area_threshold = 10000

    found_melasma_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area_threshold < area < max_area_threshold:  # 筛选符合面积的轮廓
            found_melasma_count += 1
            # 绘制轮廓 (绿色，线宽1)
            cv2.drawContours(image_with_melasma, [contour], -1, (0, 255, 0), 1)

            # 计算并标注中心点 (红色圆点，半径3)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.circle(image_with_melasma, (cX, cY), 3, (0, 0, 255), -1)

    print(f"共检测到 {found_melasma_count} 个潜在黄褐斑区域。")
    cv2.imshow('Segmented Melasma with Centers', image_with_melasma)

    # 等待用户按键，然后关闭所有窗口
    print("\n--- 处理完成。按下任意键关闭窗口。---")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- 运行主函数 ---
if __name__ == '__main__':
    # 请将 'your_face_patch.jpg' 替换为你的实际图片路径
    segment_melasma_with_params(image_path='melasma3.png')