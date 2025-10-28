import cv2
import numpy as np
import gradio as gr
import socket

# import os
# os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

# 初始化全局变量，存储控制点和目标点
points_src = []
points_dst = []
image = None

# 上传图像时清空控制点和目标点
def upload_image(img):
    global image, points_src, points_dst
    points_src.clear()  # 清空控制点
    points_dst.clear()  # 清空目标点
    image = img
    return img

# 记录点击点事件，并标记点在图像上，同时在成对的点间画箭头
def record_points(image, evt: gr.SelectData):
    global points_src, points_dst

    x, y = evt.index[0], evt.index[1]  # 获取点击的坐标
    
    # 判断奇偶次来分别记录控制点和目标点
    if len(points_src) == len(points_dst):
        points_src.append([x, y])  # 奇数次点击为控制点
        print(f"添加控制点: ({x}, {y})")
    else:
        points_dst.append([x, y])  # 偶数次点击为目标点
        print(f"添加目标点: ({x}, {y})")
    
    # 在图像上标记点（蓝色：控制点，红色：目标点），并画箭头
    marked_image = image.copy()
    for pt in points_src:
        cv2.circle(marked_image, tuple(pt), 8, (255, 0, 0), -1)  # 蓝色表示控制点
    for pt in points_dst:
        cv2.circle(marked_image, tuple(pt), 8, (0, 0, 255), -1)  # 红色表示目标点
    
    # 画出箭头，表示从控制点到目标点的映射
    for i in range(min(len(points_src), len(points_dst))):
        cv2.arrowedLine(marked_image, tuple(points_src[i]), tuple(points_dst[i]), (0, 255, 0), 2)  # 绿色箭头表示映射

    return marked_image

# 执行仿射变换
def point_guided_deformation(image, source_pts, target_pts, alpha=1.0, eps=1e-8):
    """ 
    image: 输入图像，要进行变形的原始图片
    source_pts: 源控制点数组，用户点击的蓝色点（变形前的参考点）
    target_pts: 目标控制点数组，用户点击的红色点（变形后要达到的位置）
    alpha: 变形强度参数，控制变形程度 RBF: 0.1轻微变形，控制点移动的影响范围很大  1.0  2.0  5.0非常强烈的局部变形   MLS:0.5 平滑变形，远距离点也有较大影响  1.0 正常权重衰减（默认）  2.0 强局部性，只有很近的控制点有影响 
    eps: 极小值，用于防止数值计算中的除零错误

    Return
    ------
        A deformed image.
    """

    if len(source_pts) == 0 or len(target_pts) == 0:
        return np.array(image)
    
    
    warped_image = np.array(image)

    ### FILL: 基于MLS or RBF 实现 image warping
    '''
    # 移动最小二乘法(MLS)和径向基函数(RBF)
    MLS:
    1. 局部权重：距离当前点越近的控制点，对它的影响越大

    2. 逐点计算：为图像中的每个像素都计算一个变换矩阵

    3. 平滑过渡：确保变形在整个图像上是平滑的，没有突兀的跳跃

    4. 计算成本较高（每个点都需要计算），保持局部结构

    5. 流程--计算p到所有控制点的距离和权重、基于权重为p计算局部仿射变换、应用变换得到p的新位置

    RBF:
    1. 基函数：每个控制点对都定义一个影响函数（如高斯函数、薄板样条等）

    2. 线性组合：最终的变形是所有基函数的加权和

    3. 全局求解：一次性解出所有权重系数

    4. 基于函数插值理论

    5. 构建RBF矩阵(控制点之间的距离)、求解权重系数（线性方程组）、对每个像素：新位置 = 原位置 + Σ[权重 * RBF(距离)]
    '''
    h, w = warped_image.shape[:2]       # 三维数组 (height, width, channels),[:2] 是切片操作，只取前两个元素(height, width)
    
    # 创建网格坐标
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    grid_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)      # ravel():将二维数组展平为一维  column_stack(): 按列堆叠，创建坐标对

    # 使用RBF进行变形，传入alpha参数
    deformed_coords = rbf_deformation(grid_coords, source_pts, target_pts, alpha=alpha)

    # 重新整形为图像尺寸
    map_x = deformed_coords[: 0].reshape(h, w).astype(np.float32)
    map_y = deformed_coords[: 1].reshape(h, w).astype(np.float32)

    '''
    # 假设 deformed_coords 包含4个点的变形后坐标
    deformed_coords = np.array([
        [10.5, 20.3],  # 点0: (x=10.5, y=20.3)
        [11.2, 21.1],  # 点1: (x=11.2, y=21.1)
        [12.8, 19.7],  # 点2: (x=12.8, y=19.7)
        [13.1, 22.4]   # 点3: (x=13.1, y=22.4)
    ])
    # 提取X坐标
    x_coords = deformed_coords[:, 0]  # [10.5, 11.2, 12.8, 13.1]

    # 假设 h=2, w=2, 重新整形
    map_x = x_coords.reshape(2, 2)  # [[10.5, 11.2], [12.8, 13.1]]
    '''
    warped_image = cv2.remap(warped_image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # cv2.INTER_LINEAR 插值方法 通过周围4个像素的加权平均计算新像素值  borderMode=cv2.BORDER_REFLECT 边界处理模式 当映射坐标超出图像边界时，使用边界反射值
    '''
    # 假设图像宽度=100像素
    # 映射坐标 = 105 (超出边界)
    # BORDER_REFLECT会反射为: 100 - (105 - 100) = 95
    # 映射坐标 = -5 (超出边界)  
    # BORDER_REFLECT会反射为: 0 + (5) = 5
    '''

    return warped_image

def rbf_deformation(points, source_pts, target_pts, alpha=1.0, rbf_type='thin_plate'):
    '''
    基于径向基函数的变形
    return
        变形后所有像素点的新坐标
    '''
    n_control = len(source_pts)
    if n_control == 0:
        return points
    
    # 使用alpha缩放位移向量，控制变形强度
    # alpha=1: 完全变形; alpha=0.5: 一半变形; alpha=2: 双倍变形
    displacements = (target_pts - source_pts)*alpha

    # 构建RBF矩阵
    K = np.zeros((n_control, n_control))
    for i in range(n_control):
        for j in range(n_control):
            r = np.linalg.norm(source_pts[i] - source_pts[j])       # 计算两个控制点之间的欧几里得距离（直线距离）
            # 在基函数中使用alpha控制尺度
            K[i, j] = rbf_kernel(r, rbf_type, alpha)

    # 添加正则化以防止矩阵奇异
    K += np.eye(n_control) * 1e-8       # np.eye(n_control) 单位矩阵

    # 求解线性方程组K × weights = displacements  
    weights = np.linalg.solve(K, displacements)
    # K: RBF矩阵 (n_control × n_control)  weights: 待求的权重系数 (n_control × 2)  displacements: 已知位移向量 (n_control × 2)
         
    # 应用变形到所有点
    deformed_points = points.copy()
    for i in range(len(points)):
        displacement = np.zeros(2)
        for j in range(n_control):
            r = np.linalg.norm(points[i] - source_pts[j])
            displacement += weights[j] * rbf_kernel(r, rbf_type, alpha)
        deformed_points[i] += displacement
    return deformed_points

def rbf_kernel(r, rbf_type='thin_plate', alpha=1.0):
    """
    径向基函数核,加入alpha参数控制尺度
    return
        一个标量值，表示在给定距离下的基函数值（影响权重）
    """

    # 使用alpha调整距离尺度
    scaled_r = r / (alpha + 1e-8)

    if rbf_type == 'thin_plate':    # 薄板样条,在r=0处平滑，适合插值问题, 图像变形、曲面拟合
        return scaled_r**2 * np.log(scaled_r+1e-8) if scaled_r > 0 else 0
    elif rbf_type == 'gaussian':    # 高斯函数, 快速衰减，局部性强, 机器学习、滤波处理
        return np.exp(-(scaled_r**2))
    elif rbf_type == 'multquadric': # 多重二次函数, 缓慢衰减，全局影响, 
        return np.sqrt(1+scaled_r**2)
    else:
        return scaled_r**2 * np.log(scaled_r+1e-8) if scaled_r > 0 else 0

def run_warping():
    global points_src, points_dst, image ### fetch global variables

    # warped_image = point_guided_deformation(image, np.array(points_src), np.array(points_dst))
    warped_image = point_guided_deformation(image, np.array(points_src), np.array(points_dst))
    print("✅ 变形完成")
    return warped_image

# 清除选中点
def clear_points():
    global points_src, points_dst
    points_src.clear()
    points_dst.clear()
    print("🗑️ 已清除所有点")
    return image  # 返回未标记的原图

# 使用 Gradio 构建界面
with gr.Blocks() as demo:
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="上传图片", interactive=True, width=800, height=200)
            point_select = gr.Image(label="点击选择控制点和目标点", interactive=True, width=800, height=800)
            
        with gr.Column():
            result_image = gr.Image(label="变换结果", width=800, height=400)
    
    # 按钮
    run_button = gr.Button("Run Warping")
    clear_button = gr.Button("Clear Points")  # 添加清除按钮
    
    # 上传图像的交互
    input_image.upload(upload_image, [input_image], [point_select])
    # 选择点的交互，点选后刷新图像
    point_select.select(record_points, [point_select], [point_select])
    # 点击运行 warping 按钮，计算并显示变换后的图像
    run_button.click(run_warping, None, [result_image])
    # 点击清除按钮，清空所有已选择的点
    clear_button.click(clear_points, None, [point_select])

if __name__=='__main__':
        
    # 启动 Gradio 应用
    # demo.launch(share=True)
    # demo.launch()
    
    print("=" * 50)
    print("🚀 RBF图像变形工具启动中...")
    print("📡 访问地址:")
    print(f"   本地访问: http://127.0.0.1:7860")
    print("💡 从宿主机浏览器访问网络地址")
    print("=" * 50)
    
    # 虚拟机优化启动
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,      # 不使用公共链接，避免frpc问题
        inbrowser=True,  # 虚拟机中自动打开浏览器
        show_error=True,
        quiet=False
    )
