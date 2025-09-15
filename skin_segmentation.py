import cv2
import numpy as np

# --- 全局变量和配置 ---
original_bgr = None
denoised_image = None
target_channel_for_canny = None  # 最终用于Canny的亮度通道

# Canny 阈值的初始值
canny_threshold1 = 40
canny_threshold2 = 120

# CLAHE 参数 (全局设置，不通过滑动条调整，但你可以在代码中修改)
# 尝试更激进的 clipLimit，例如 8.0, 10.0, 12.0
clahe_clip_limit = 2.0
# 尝试更小的 tileGridSize，例如 (4,4), (6,6)
clahe_tile_grid_size = (6, 6)

# 选择颜色空间和要增强的通道
# 可选值: 'L' (LAB空间的亮度通道), 'V' (HSV空间的明度通道)
COLOR_SPACE_AND_CHANNEL = 'L'  # <-- 在这里切换 'L' 或 'V'


# --- 回调函数和核心处理逻辑 ---
def apply_brightness_clahe():
    """根据选择的颜色空间，对亮度通道应用CLAHE并准备Canny输入"""
    global target_channel_for_canny

    # 创建CLAHE对象
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid_size)

    if COLOR_SPACE_AND_CHANNEL == 'L':
        # 转换为 LAB 并分离通道
        lab_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2LAB)
        L_channel, A_channel, B_channel = cv2.split(lab_image)
        # 对L通道应用CLAHE
        target_channel_for_canny = clahe.apply(L_channel)
        print(f"已对 LAB 空间的 L 通道应用 CLAHE (clipLimit={clahe_clip_limit}, gridSize={clahe_tile_grid_size})。")
        cv2.imshow('Enhanced L Channel (CLAHE)', target_channel_for_canny)

        # 重新合并，用于显示完整的增强图像（只增强L通道）
        final_merged_lab_for_display = cv2.merge([target_channel_for_canny, A_channel, B_channel])
        enhanced_bgr_display = cv2.cvtColor(final_merged_lab_for_display, cv2.COLOR_LAB2BGR)
        cv2.imshow('Image after LAB Conversion & L-channel CLAHE', enhanced_bgr_display)

    elif COLOR_SPACE_AND_CHANNEL == 'V':
        # 转换为 HSV 并分离通道
        hsv_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2HSV)
        H_channel, S_channel, V_channel = cv2.split(hsv_image)
        # 对V通道应用CLAHE
        target_channel_for_canny = clahe.apply(V_channel)
        print(f"已对 HSV 空间的 V 通道应用 CLAHE (clipLimit={clahe_clip_limit}, gridSize={clahe_tile_grid_size})。")
        cv2.imshow('Enhanced V Channel (CLAHE)', target_channel_for_canny)

        # 重新合并，用于显示完整的增强图像（只增强V通道）
        final_merged_hsv_for_display = cv2.merge([H_channel, S_channel, target_channel_for_canny])
        enhanced_bgr_display = cv2.cvtColor(final_merged_hsv_for_display, cv2.COLOR_HSV2BGR)
        cv2.imshow('Image after HSV Conversion & V-channel CLAHE', enhanced_bgr_display)
    else:
        print("错误：未知的颜色空间通道选择。请选择 'L' 或 'V'。")
        target_channel_for_canny = denoised_image  # 备用方案，使用去噪后的原始图像灰度
        cv2.imshow('Using Denoised Gray for Canny', cv2.cvtColor(denoised_image, cv2.COLOR_BGR2GRAY))


def update_canny_edges(val=None):
    """
    当滑动条值改变时，更新Canny边缘并显示。
    """
    global canny_threshold1, canny_threshold2, original_bgr, target_channel_for_canny

    # 从滑动条获取当前阈值
    canny_threshold1 = cv2.getTrackbarPos('Threshold1', 'Canny Edge Control')
    canny_threshold2 = cv2.getTrackbarPos('Threshold2', 'Canny Edge Control')

    # 确保 threshold2 不小于 threshold1
    if canny_threshold1 >= canny_threshold2:
        canny_threshold2 = canny_threshold1 + 1
        cv2.setTrackbarPos('Threshold2', 'Canny Edge Control', canny_threshold2)

    # 应用Canny算子
    if target_channel_for_canny is not None:
        canny_edges = cv2.Canny(target_channel_for_canny, canny_threshold1, canny_threshold2)
        cv2.imshow('Canny Edges', canny_edges)

        # 在原始图像上绘制轮廓
        contours, _ = cv2.findContours(canny_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        image_with_contours = original_bgr.copy()
        cv2.drawContours(image_with_contours, contours, -1, (0, 255, 0), 2)  # 绿色轮廓
        cv2.imshow('Original Image with Canny Contours', image_with_contours)
    else:
        print("错误：Canny 输入通道尚未准备好。")


# --- 主处理流程 ---
def main_processing(image_path='example_face_patch.jpg'):
    global original_bgr, denoised_image, L_channel, A_channel, B_channel, target_channel_for_canny

    print(f"--- 1. 加载图像：{image_path} ---")
    try:
        original_bgr = cv2.imread(image_path)
        if original_bgr is None:
            raise FileNotFoundError(f"错误：未找到图像文件：{image_path}")
        print("原始图像已加载。")

    except Exception as e:
        print(f"加载图像时发生错误：{e}")

    # --- 2. 高斯滤波去噪 ---
    print("\n--- 2. 进行高斯滤波去噪 ---")
    gaussian_ksize = (7, 7)  # 调整此参数：(5,5) - (11,11) 之间
    denoised_image = cv2.GaussianBlur(original_bgr, gaussian_ksize, 0)
    print(f"已应用高斯滤波 (ksize={gaussian_ksize})。")
    cv2.imshow(f'Denoised Image (Gaussian ksize={gaussian_ksize})', denoised_image)
    cv2.waitKey(1)

    # --- 3. 颜色空间转换与局部对比度增强 (CLAHE) ---
    print(f"\n--- 3. 转换为 {COLOR_SPACE_AND_CHANNEL} 颜色空间并增强亮度通道对比度 ---")
    apply_brightness_clahe()
    cv2.waitKey(1)

    # --- 4. 设置 Canny 阈值滑动条和显示窗口 ---
    print("\n--- 4. 设置 Canny 阈值滑动条 ---")
    cv2.namedWindow('Canny Edge Control')
    cv2.createTrackbar('Threshold1', 'Canny Edge Control', canny_threshold1, 255, update_canny_edges)
    cv2.createTrackbar('Threshold2', 'Canny Edge Control', canny_threshold2, 255, update_canny_edges)

    # 初始调用一次更新，显示Canny结果
    update_canny_edges()

    print("\n--- Canny 边缘检测交互式调整 ---")
    print("在 'Canny Edge Control' 窗口中拖动滑动条调整阈值。")
    print("观察 'Canny Edges' 和 'Original Image with Canny Contours' 窗口的效果。")
    print("按下 'q' 键或 'Esc' 键退出程序。")

    # 保持窗口打开，直到用户按下 'q' 或 'Esc' 键
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' 或 Esc 键
            break

    cv2.destroyAllWindows()  # 关闭所有OpenCV窗口


# --- 运行主函数 ---
if __name__ == '__main__':
    # 将 'your_face_patch.jpg' 替换为你的实际图片路径
    main_processing(image_path='melasma1.png')