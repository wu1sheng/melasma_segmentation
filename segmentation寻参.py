import cv2
import numpy as np

# --- 全局变量和配置 ---
original_bgr = None
denoised_image = None
current_mask = None  # 用于存储当前的二值掩膜

COLOR_SPACE = 'ycrcb'

# 初始阈值范围 (会通过滑动条更新)
# HSV 范围: H [0, 179], S [0, 255], V [0, 255]
# YCrCb 范围: Y [0, 255], Cr [0, 255], Cb [0, 255]
initial_params = {
    'hsv': {
        'h_min': 0, 'h_max': 179,
        's_min': 50, 's_max': 255,
        'v_min': 0, 'v_max': 255
    },
    'ycrcb': {
        'y_min': 0, 'y_max': 255,
        'cr_min': 130, 'cr_max': 170,
        'cb_min': 130, 'cb_max': 170
    }
}

# 形态学操作核大小 (初始值，将通过滑动条调整)
morph_kernel_size_open_val = 1  # 滑动条值，对应实际核大小 2*val+1 (初始 ksize=3)
morph_kernel_size_close_val = 1  # 滑动条值，对应实际核大小 2*val+1 (初始 ksize=3)

# 轮廓面积筛选阈值 (初始值，将通过滑动条调整)
min_contour_area = 100
max_contour_area = 50000

# 用于存储当前滑动条值的字典
current_trackbar_values = {}


# --- 回调函数和核心处理逻辑 ---

def get_current_trackbar_values():
    """从滑动条获取所有当前参数值并存储到全局字典"""
    global current_trackbar_values

    if COLOR_SPACE == 'hsv':
        current_trackbar_values['h_min'] = cv2.getTrackbarPos('H_Min', 'Control Panel')
        current_trackbar_values['h_max'] = cv2.getTrackbarPos('H_Max', 'Control Panel')
        current_trackbar_values['s_min'] = cv2.getTrackbarPos('S_Min', 'Control Panel')
        current_trackbar_values['s_max'] = cv2.getTrackbarPos('S_Max', 'Control Panel')
        current_trackbar_values['v_min'] = cv2.getTrackbarPos('V_Min', 'Control Panel')
        current_trackbar_values['v_max'] = cv2.getTrackbarPos('V_Max', 'Control Panel')
    elif COLOR_SPACE == 'ycrcb':
        current_trackbar_values['y_min'] = cv2.getTrackbarPos('Y_Min', 'Control Panel')
        current_trackbar_values['y_max'] = cv2.getTrackbarPos('Y_Max', 'Control Panel')
        current_trackbar_values['cr_min'] = cv2.getTrackbarPos('Cr_Min', 'Control Panel')
        current_trackbar_values['cr_max'] = cv2.getTrackbarPos('Cr_Max', 'Control Panel')
        current_trackbar_values['cb_min'] = cv2.getTrackbarPos('Cb_Min', 'Control Panel')
        current_trackbar_values['cb_max'] = cv2.getTrackbarPos('Cb_Max', 'Control Panel')

    current_trackbar_values['morph_open_kernel'] = cv2.getTrackbarPos('Morph_Open_Kernel', 'Control Panel')
    current_trackbar_values['morph_close_kernel'] = cv2.getTrackbarPos('Morph_Close_Kernel', 'Control Panel')
    current_trackbar_values['min_area'] = cv2.getTrackbarPos('Min_Area', 'Control Panel')
    current_trackbar_values['max_area'] = cv2.getTrackbarPos('Max_Area', 'Control Panel')


def process_image():
    global current_mask

    if denoised_image is None:
        return

    get_current_trackbar_values()  # 更新滑动条值

    # 1. 颜色空间转换
    if COLOR_SPACE == 'hsv':
        converted_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2HSV)
        lower = np.array(
            [current_trackbar_values['h_min'], current_trackbar_values['s_min'], current_trackbar_values['v_min']])
        upper = np.array(
            [current_trackbar_values['h_max'], current_trackbar_values['s_max'], current_trackbar_values['v_max']])
    elif COLOR_SPACE == 'ycrcb':
        converted_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2YCrCb)
        lower = np.array(
            [current_trackbar_values['y_min'], current_trackbar_values['cr_min'], current_trackbar_values['cb_min']])
        upper = np.array(
            [current_trackbar_values['y_max'], current_trackbar_values['cr_max'], current_trackbar_values['cb_max']])
    else:
        print("错误：不支持的颜色空间。")
        return

    # 2. 颜色阈值分割，创建二值掩膜
    current_mask = cv2.inRange(converted_image, lower, upper)
    cv2.imshow('1. Color Threshold Mask', current_mask)

    # 3. 形态学处理
    kernel_open_val = current_trackbar_values['morph_open_kernel']
    kernel_close_val = current_trackbar_values['morph_close_kernel']

    # 确保核大小是奇数且大于0
    kernel_open_size = max(1, kernel_open_val * 2 + 1)
    kernel_close_size = max(1, kernel_close_val * 2 + 1)

    opening_kernel = np.ones((kernel_open_size, kernel_open_size), np.uint8)
    closing_kernel = np.ones((kernel_close_size, kernel_close_size), np.uint8)

    # 开运算：去除小噪声
    morphed_mask = cv2.morphologyEx(current_mask, cv2.MORPH_OPEN, opening_kernel)
    # 闭运算：连接区域，填充孔洞
    morphed_mask = cv2.morphologyEx(morphed_mask, cv2.MORPH_CLOSE, closing_kernel)
    cv2.imshow('2. Morphed Mask', morphed_mask)

    # 4. 查找并筛选轮廓
    contours, _ = cv2.findContours(morphed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 复制原图用于绘制，避免修改原始图像
    image_with_contours_and_centers = original_bgr.copy()

    filtered_contours = []
    current_min_area = current_trackbar_values['min_area']
    current_max_area = current_trackbar_values['max_area']

    for contour in contours:
        area = cv2.contourArea(contour)
        if current_min_area < area < current_max_area:
            filtered_contours.append(contour)

            # 5. 标注中心点 (质心)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                # 绘制更小的红色圆点
                cv2.circle(image_with_contours_and_centers, (cX, cY), 3, (0, 0, 255), -1)

                # 绘制筛选后的轮廓，线宽更细
    cv2.drawContours(image_with_contours_and_centers, filtered_contours, -1, (0, 255, 0), 1)  # 绿色轮廓，线宽为1
    cv2.imshow('3. Segmented Melasma with Centers', image_with_contours_and_centers)


def on_trackbar_change(val):
    """滑动条回调函数"""
    process_image()


def main_processing_color_segmentation(image_path='example_face_patch.jpg'):
    global original_bgr, denoised_image

    print(f"--- 1. 加载图像：{image_path} ---")
    try:
        original_bgr = cv2.imread(image_path)
        if original_bgr is None:
            raise FileNotFoundError(f"错误：未找到图像文件：{image_path}")
        print("原始图像已加载。")

    except Exception as e:
        print(f"加载图像时发生错误：{e}")
        print("将创建一个合成图像用于演示。")
        original_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.circle(original_bgr, (150, 150), 80, (200, 150, 100), -1)
        cv2.circle(original_bgr, (120, 120), 20, (50, 20, 10), -1)
        cv2.circle(original_bgr, (180, 160), 15, (80, 40, 20), -1)
        noise = np.random.randint(-20, 20, original_bgr.shape, dtype=np.int16)
        original_bgr = np.clip(original_bgr + noise, 0, 255).astype(np.uint8)

    cv2.imshow('Original Image', original_bgr)
    cv2.waitKey(1)

    # --- 2. 高斯滤波去噪 ---
    print("\n--- 2. 进行高斯滤波去噪 ---")
    gaussian_ksize = (9, 9)
    denoised_image = cv2.GaussianBlur(original_bgr, gaussian_ksize, 0)
    print(f"已应用高斯滤波 (ksize={gaussian_ksize})。")
    cv2.imshow(f'Denoised Image (Gaussian ksize={gaussian_ksize})', denoised_image)
    cv2.waitKey(1)

    # --- 3. 设置控制面板滑动条 ---
    print(f"\n--- 3. 设置 {COLOR_SPACE.upper()} 颜色阈值、形态学核大小及面积筛选滑动条 ---")
    cv2.namedWindow('Control Panel')

    # 根据选择的颜色空间创建对应的滑动条
    if COLOR_SPACE == 'hsv':
        cv2.createTrackbar('H_Min', 'Control Panel', initial_params['hsv']['h_min'], 179, on_trackbar_change)
        cv2.createTrackbar('H_Max', 'Control Panel', initial_params['hsv']['h_max'], 179, on_trackbar_change)
        cv2.createTrackbar('S_Min', 'Control Panel', initial_params['hsv']['s_min'], 255, on_trackbar_change)
        cv2.createTrackbar('S_Max', 'Control Panel', initial_params['hsv']['s_max'], 255, on_trackbar_change)
        cv2.createTrackbar('V_Min', 'Control Panel', initial_params['hsv']['v_min'], 255, on_trackbar_change)
        cv2.createTrackbar('V_Max', 'Control Panel', initial_params['hsv']['v_max'], 255,
                           on_trackbar_change)  # Use initial_params for V_Max
    elif COLOR_SPACE == 'ycrcb':
        cv2.createTrackbar('Y_Min', 'Control Panel', initial_params['ycrcb']['y_min'], 255, on_trackbar_change)
        cv2.createTrackbar('Y_Max', 'Control Panel', initial_params['ycrcb']['y_max'], 255, on_trackbar_change)
        cv2.createTrackbar('Cr_Min', 'Control Panel', initial_params['ycrcb']['cr_min'], 255, on_trackbar_change)
        cv2.createTrackbar('Cr_Max', 'Control Panel', initial_params['ycrcb']['cr_max'], 255, on_trackbar_change)
        cv2.createTrackbar('Cb_Min', 'Control Panel', initial_params['ycrcb']['cb_min'], 255, on_trackbar_change)
        cv2.createTrackbar('Cb_Max', 'Control Panel', initial_params['ycrcb']['cb_max'], 255, on_trackbar_change)
    else:
        print("错误：未知的颜色空间选择，无法创建颜色阈值滑动条。")
        cv2.destroyAllWindows()
        return

    # 形态学核大小滑动条 (值 x 对应实际核大小 2x+1)
    cv2.createTrackbar('Morph_Open_Kernel', 'Control Panel', morph_kernel_size_open_val, 10, on_trackbar_change)
    cv2.createTrackbar('Morph_Close_Kernel', 'Control Panel', morph_kernel_size_close_val, 10, on_trackbar_change)

    # 面积筛选滑动条
    cv2.createTrackbar('Min_Area', 'Control Panel', min_contour_area, 10000, on_trackbar_change)
    cv2.createTrackbar('Max_Area', 'Control Panel', max_contour_area, 100000, on_trackbar_change)

    # 初始调用一次处理，显示结果
    process_image()

    print("\n--- 黄褐斑分割交互式调试 ---")
    print("在 'Control Panel' 窗口中拖动滑动条调整参数。")
    print(f"当前颜色空间: {COLOR_SPACE.upper()}")
    print("观察 '1. Color Threshold Mask', '2. Morphed Mask' 和 '3. Segmented Melasma with Centers' 窗口的效果。")
    print("按下 'q' 键或 'Esc' 键退出程序，并打印最终参数。")

    # 保持窗口打开，直到用户按下 'q' 或 'Esc' 键
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' 或 Esc 键
            break

    # --- 打印最终调试好的参数 ---
    print("\n--- 调试完成，最终参数如下 ---")
    print(f"颜色空间: {COLOR_SPACE.upper()}")
    if COLOR_SPACE == 'hsv':
        print(f"  H_Min: {current_trackbar_values['h_min']}")
        print(f"  H_Max: {current_trackbar_values['h_max']}")
        print(f"  S_Min: {current_trackbar_values['s_min']}")
        print(f"  S_Max: {current_trackbar_values['s_max']}")
        print(f"  V_Min: {current_trackbar_values['v_min']}")
        print(f"  V_Max: {current_trackbar_values['v_max']}")
    elif COLOR_SPACE == 'ycrcb':
        print(f"  Y_Min: {current_trackbar_values['y_min']}")
        print(f"  Y_Max: {current_trackbar_values['y_max']}")
        print(f"  Cr_Min: {current_trackbar_values['cr_min']}")
        print(f"  Cr_Max: {current_trackbar_values['cr_max']}")
        print(f"  Cb_Min: {current_trackbar_values['cb_min']}")
        print(f"  Cb_Max: {current_trackbar_values['cb_max']}")

    print(
        f"形态学开运算核大小 (Slider Value): {current_trackbar_values['morph_open_kernel']} (Actual ksize: {current_trackbar_values['morph_open_kernel'] * 2 + 1})")
    print(
        f"形态学闭运算核大小 (Slider Value): {current_trackbar_values['morph_close_kernel']} (Actual ksize: {current_trackbar_values['morph_close_kernel'] * 2 + 1})")
    print(f"最小轮廓面积: {current_trackbar_values['min_area']}")
    print(f"最大轮廓面积: {current_trackbar_values['max_area']}")
    print("---------------------------------")

    cv2.destroyAllWindows()  # 关闭所有OpenCV窗口


# --- 运行主函数 ---
if __name__ == '__main__':
    main_processing_color_segmentation(image_path='melasma3.png')