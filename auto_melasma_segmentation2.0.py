import cv2
import numpy as np

def calculate_melasma_percentage(image_path='your_face_patch.jpg'):

    try:
        original_bgr = cv2.imread(image_path)
        if original_bgr is None:
            raise FileNotFoundError(f"错误：未找到图像文件：{image_path}")
    except Exception as e:
        print(f"加载图像时发生错误：{e}")

    # 获取图片总面积
    image_height, image_width, _ = original_bgr.shape
    total_image_pixels = image_height * image_width

    cv2.imshow('Original Image', original_bgr)
    cv2.waitKey(1)

    # --- 高斯滤波去噪 ---
    gaussian_ksize = (9, 9)
    denoised_image = cv2.GaussianBlur(original_bgr, gaussian_ksize, 0)
    cv2.imshow(f'Denoised Image (Gaussian ksize={gaussian_ksize})', denoised_image)
    cv2.waitKey(1)

    # --- 核心分割逻辑（作为单独函数方便多次调用） ---
    def perform_segmentation(current_cr_min, current_cb_max):
        # 最佳 YCrCb 参数
        y_min, y_max = 127, 177
        cr_max = 174
        cb_min = 86

        lower_ycrcb = np.array([y_min, current_cr_min, cb_min])
        upper_ycrcb = np.array([y_max, cr_max, current_cb_max])

        ycrcb_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2YCrCb)
        color_mask = cv2.inRange(ycrcb_image, lower_ycrcb, upper_ycrcb)

        # 形态学处理
        morph_open_actual_ksize = 1
        morph_close_actual_ksize = 3

        opening_kernel = np.ones((morph_open_actual_ksize, morph_open_actual_ksize), np.uint8)
        closing_kernel = np.ones((morph_close_actual_ksize, morph_close_actual_ksize), np.uint8)

        morphed_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, opening_kernel)
        morphed_mask = cv2.morphologyEx(morphed_mask, cv2.MORPH_CLOSE, closing_kernel)

        contours, _ = cv2.findContours(morphed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 面积阈值
        min_area_threshold = 500
        max_area_threshold = 10000

        filtered_contours = []
        total_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area_threshold < area < max_area_threshold:
                filtered_contours.append(contour)
                total_area += area

        return filtered_contours, total_area

    # --- 自动选择最佳 Cr_min ---
    best_cr_min_found = None
    max_total_area_cr = -1

    cr_min_test_range = range(154, 156)

    # 默认 Cb_max 用于 Cr_min 搜索
    default_cb_max_for_cr_search = 111

    for cr_val in cr_min_test_range:
        contours, total_area = perform_segmentation(
            current_cr_min=cr_val,
            current_cb_max=default_cb_max_for_cr_search
        )

        if total_area > max_total_area_cr:
            max_total_area_cr = total_area
            best_cr_min_found = cr_val

    if best_cr_min_found is None:
        best_cr_min_found = 155  # 如果没找到，退回到默认值

    # --- 自动选择最佳 Cb_max (基于已确定的最佳 Cr_min) ---
    best_cb_max_found = None
    max_total_area_cb = -1
    final_best_contours = []

    cb_max_test_range = range(108, 112)  # 108, 109, 110, 111

    for cb_val in cb_max_test_range:
        contours, total_area = perform_segmentation(
            current_cr_min=best_cr_min_found,
            current_cb_max=cb_val
        )

        if total_area > max_total_area_cb:
            max_total_area_cb = total_area
            best_cb_max_found = cb_val
            final_best_contours = contours

    if best_cb_max_found is None:
        best_cb_max_found = 111
        final_best_contours, max_total_area_cb = perform_segmentation(
            current_cr_min=best_cr_min_found,
            current_cb_max=best_cb_max_found
        )

    # --- 计算并打印黄褐斑总面积百分比和数量 ---
    total_melasma_pixels = max_total_area_cb
    melasma_percentage = (total_melasma_pixels / total_image_pixels) * 100 if total_image_pixels > 0 else 0
    melasma_count = len(final_best_contours) # 统计筛选后的轮廓数量

    print(f"黄褐斑面积占图片总面积的百分比： {melasma_percentage:.2f}%")
    print(f"检测到的黄褐斑数量： {melasma_count} 个")
    # --- 显示最终结果 ---
    image_with_melasma = original_bgr.copy()

    found_melasma_count = 0
    for contour in final_best_contours:
        found_melasma_count += 1
        cv2.drawContours(image_with_melasma, [contour], -1, (0, 255, 0), 1)  # 绿色轮廓，线宽1

        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.circle(image_with_melasma, (cX, cY), 1, (0, 0, 255), -1)  # 红色圆点，半径3

    cv2.imshow('Segmented Melasma with Centers (Final Result)', image_with_melasma)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- 运行主函数 ---
if __name__ == '__main__':
    calculate_melasma_percentage(image_path='melasma3.png')