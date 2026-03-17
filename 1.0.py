import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ===================== 全局配置参数（可根据需求修改） =====================
# 1. 摄像头/视频配置
CAPTURE_SOURCE = 0  # 0=内置摄像头，1=外接摄像头，也可改为视频文件路径（如"test.mp4"）
SAVE_VIDEO_PATH = "processed_video.mp4"  # 处理后视频的保存路径
TRAJ_IMAGE_PATH = "trajectory_plot.png"  # 轨迹曲线的保存路径

# 2. 颜色分割配置（以红色为例，可替换为其他颜色的HSV范围）
# 红色HSV范围（两段：0-10 和 170-180）
LOWER_COLOR1 = np.array([0, 40, 40])
UPPER_COLOR1 = np.array([10, 255, 255])
LOWER_COLOR2 = np.array([170, 40, 40])
UPPER_COLOR2 = np.array([180, 255, 255])

# 3. 形态学操作核（用于去除噪点）
MORPH_KERNEL = np.ones((5, 5), np.uint8)

# 4. 轨迹分析配置
TRAJ_COLOR = (0, 0, 255)  # 轨迹绘制颜色（红色）
TRAJ_THICKNESS = 2        # 轨迹线宽
MIN_CONTOUR_AREA = 100    # 最小轮廓面积（过滤噪点）

# ===================== 初始化变量 =====================
# 1. 打开视频/摄像头
cap = cv2.VideoCapture(CAPTURE_SOURCE)
if not cap.isOpened():
    raise Exception(f"无法打开视频源：{CAPTURE_SOURCE}，请检查摄像头/视频文件是否可用")

# 2. 获取视频基本参数（用于保存视频）
fps = int(cap.get(cv2.CAP_PROP_FPS))  # 帧率
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 宽度
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 高度
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 视频编码格式（MP4）

# 3. 初始化视频写入器（保存处理后的视频）
video_writer = cv2.VideoWriter(SAVE_VIDEO_PATH, fourcc, fps, (width, height))
if not video_writer.isOpened():
    raise Exception("无法初始化视频写入器，请检查保存路径是否合法")

# 4. 轨迹相关变量初始化
trajectory_points = []  # 存储色块中心坐标的列表（轨迹点）
total_distance = 0.0    # 累计运动距离（像素）
prev_point = None       # 上一帧的中心坐标（用于计算帧间距离）

# ===================== 核心处理循环 =====================
print("开始处理视频，按ESC键退出...")
while True:
    # 1. 读取视频帧
    ret, frame = cap.read()
    if not ret:
        print("视频读取完成/摄像头断开，退出处理")
        break

    # -------------------- 功能1：颜色分割与提取 --------------------
    # 转换颜色空间（OpenCV默认BGR，HSV更适合颜色分割）
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 生成颜色掩膜（提取红色区域，合并两段红色范围）
    mask1 = cv2.inRange(hsv_frame, LOWER_COLOR1, UPPER_COLOR1)
    mask2 = cv2.inRange(hsv_frame, LOWER_COLOR2, UPPER_COLOR2)
    color_mask = cv2.bitwise_or(mask1, mask2)
    # 形态学操作去噪：开运算（去小噪点）+ 闭运算（填充孔洞）
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, MORPH_KERNEL)
    # 提取颜色分割后的色块（仅保留目标颜色区域）
    color_extracted = cv2.bitwise_and(frame, frame, mask=color_mask)

    # -------------------- 功能2：边缘检测与轮廓提取 --------------------
    # 边缘检测（Canny算法，辅助轮廓提取）
    edges = cv2.Canny(color_mask, 50, 150)
    # 轮廓提取（仅提取最外层轮廓，压缩轮廓点）
    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    current_center = None  # 存储当前帧色块的中心坐标
    if contours:
        # 找到面积最大的轮廓（过滤小噪点轮廓）
        max_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(max_contour) > MIN_CONTOUR_AREA:
            # 绘制轮廓（绿色，线宽2）
            cv2.drawContours(frame, [max_contour], -1, (0, 255, 0), 2)
            # 绘制边缘（红色，线宽1，叠加在帧上）
            frame[edges > 0] = [0, 0, 255]
            
            # 计算轮廓中心坐标（矩计算）
            M = cv2.moments(max_contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                current_center = (cx, cy)
                # 绘制中心圆点（蓝色，半径5，实心）
                cv2.circle(frame, current_center, 5, (255, 0, 0), -1)
                # 标注中心坐标（黄色文字）
                cv2.putText(frame, f"Center: ({cx},{cy})", (cx-60, cy-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # -------------------- 功能3：运动轨迹分析与实时展示 --------------------
    if current_center is not None:
        # 将当前中心坐标加入轨迹列表
        trajectory_points.append(current_center)
        # 计算帧间运动距离（欧氏距离）并累加总距离
        if prev_point is not None:
            dx = current_center[0] - prev_point[0]
            dy = current_center[1] - prev_point[1]
            frame_distance = np.sqrt(dx**2 + dy**2)
            total_distance += frame_distance
        # 更新上一帧坐标
        prev_point = current_center
    
    # 实时绘制运动轨迹（连接所有轨迹点）
    if len(trajectory_points) >= 2:
        for i in range(1, len(trajectory_points)):
            cv2.line(frame, trajectory_points[i-1], trajectory_points[i],
                     TRAJ_COLOR, TRAJ_THICKNESS)
    # 标注累计运动距离（左上角白色文字）
    cv2.putText(frame, f"Total Distance: {total_distance:.2f}px", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # -------------------- 保存处理后的视频帧 --------------------
    video_writer.write(frame)

    # -------------------- 显示实时画面 --------------------
    # 分窗口显示：原始帧+处理后帧、颜色分割结果、边缘检测结果
    cv2.imshow("Processed Frame (Contour+Center+Trajectory)", frame)
    cv2.imshow("Color Extracted", color_extracted)
    cv2.imshow("Edge Detection", edges)

    # 按ESC键退出循环（waitKey需≥1，保证画面流畅）
    if cv2.waitKey(1) & 0xFF == 27:
        print("用户按下ESC键，退出处理")
        break

# ===================== 处理结束：保存轨迹曲线 =====================
# 1. 释放资源（必须执行，否则摄像头/视频文件会被占用）
cap.release()
video_writer.release()
cv2.destroyAllWindows()

# 2. 绘制并保存轨迹曲线（Matplotlib）
if trajectory_points:
    # 提取x、y坐标
    x_coords = [p[0] for p in trajectory_points]
    y_coords = [p[1] for p in trajectory_points]
    
    # 创建轨迹图
    plt.figure(figsize=(10, 6))
    plt.plot(x_coords, y_coords, color='red', linewidth=2, label='Motion Trajectory')
    plt.scatter(x_coords[0], y_coords[0], color='green', s=50, label='Start Point')  # 起点
    plt.scatter(x_coords[-1], y_coords[-1], color='blue', s=50, label='End Point')    # 终点
    plt.xlabel('X Coordinate (px)')
    plt.ylabel('Y Coordinate (px)')
    plt.title(f'Motion Trajectory (Total Distance: {total_distance:.2f}px)')
    plt.legend()
    plt.grid(True)
    plt.savefig(TRAJ_IMAGE_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"轨迹曲线已保存至：{os.path.abspath(TRAJ_IMAGE_PATH)}")
else:
    print("未检测到有效轨迹，跳过轨迹图保存")

# 3. 输出视频保存路径
print(f"处理后的视频已保存至：{os.path.abspath(SAVE_VIDEO_PATH)}")
print(f"累计运动距离：{total_distance:.2f} 像素")