import gradio as gr
import cv2
import numpy as np

# 根据用户输入应用图像变换
def apply_transform(image, scale, rotation, translation_x, translation_y, flip_horizontal):
    if image is None:
        return None
        
    # 将PIL图像转换为NumPy数组
    image = np.array(image)
    # 填充图像以避免边界问题
    pad_size = min(image.shape[0], image.shape[1]) // 2
    image_new = np.zeros((pad_size*2+image.shape[0], pad_size*2+image.shape[1], 3), dtype=np.uint8) + np.array((255,255,255), dtype=np.uint8).reshape(1,1,3)
    image_new[pad_size:pad_size+image.shape[0], pad_size:pad_size+image.shape[1]] = image
    image = np.array(image_new)
    
    # 获取图像尺寸
    h, w = image.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # 从单位矩阵开始
    M_combined = np.eye(3)
    
    # 1. 缩放变换（围绕图像中心）
    if scale != 1.0:
        # 先平移到原点，缩放，再平移回中心
        T1 = np.array([[1, 0, -center_x],
                       [0, 1, -center_y],
                       [0, 0, 1]])
        
        S = np.array([[scale, 0, 0],
                      [0, scale, 0],
                      [0, 0, 1]])
        
        T2 = np.array([[1, 0, center_x],
                       [0, 1, center_y],
                       [0, 0, 1]])
        
        M_scale = T2 @ S @ T1
        M_combined = M_scale @ M_combined
    
    # 2. 旋转变换（围绕图像中心）
    if rotation != 0:
        # 将角度转换为弧度
        angle_rad = np.radians(rotation)
        
        # 先平移到原点，旋转，再平移回中心
        T1 = np.array([[1, 0, -center_x],
                       [0, 1, -center_y],
                       [0, 0, 1]])
        
        R = np.array([[np.cos(angle_rad), -np.sin(angle_rad), 0],
                      [np.sin(angle_rad), np.cos(angle_rad), 0],
                      [0, 0, 1]])
        
        T2 = np.array([[1, 0, center_x],
                       [0, 1, center_y],
                       [0, 0, 1]])
        
        M_rotate = T2 @ R @ T1
        M_combined = M_rotate @ M_combined
    
    # 3. 平移变换
    if translation_x != 0 or translation_y != 0:
        M_translate = np.array([[1, 0, translation_x],
                                [0, 1, translation_y],
                                [0, 0, 1]])
        M_combined = M_translate @ M_combined
    
    # 4. 水平翻转
    if flip_horizontal:
        M_flip = np.array([[-1, 0, w],
                           [0, 1, 0],
                           [0, 0, 1]])
        M_combined = M_flip @ M_combined
    
    # 应用组合变换
    M_affine = M_combined[:2, :]  # 转换为2x3矩阵用于warpAffine
    transformed_image = cv2.warpAffine(image, M_affine, (w, h), 
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(255, 255, 255))  # 白色边框

    return transformed_image

# Gradio界面
def interactive_transform():
    with gr.Blocks() as demo:
        gr.Markdown("## 图像变换演示平台")
        
        # 定义布局
        with gr.Row():
            # 左侧：图像输入和滑块控件
            with gr.Column():
                image_input = gr.Image(type="pil", label="上传图像")

                scale = gr.Slider(minimum=0.1, maximum=2.0, step=0.1, value=1.0, label="缩放比例")
                rotation = gr.Slider(minimum=-180, maximum=180, step=1, value=0, label="旋转角度（度）")
                translation_x = gr.Slider(minimum=-300, maximum=300, step=10, value=0, label="X轴平移")
                translation_y = gr.Slider(minimum=-300, maximum=300, step=10, value=0, label="Y轴平移")
                flip_horizontal = gr.Checkbox(label="水平翻转")
            
            # 右侧：输出图像
            image_output = gr.Image(label="变换后的图像")
        
        # 当任何滑块或复选框改变时自动更新输出
        inputs = [
            image_input, scale, rotation, 
            translation_x, translation_y, 
            flip_horizontal
        ]

        # 将输入链接到变换函数
        image_input.change(apply_transform, inputs, image_output)
        scale.change(apply_transform, inputs, image_output)
        rotation.change(apply_transform, inputs, image_output)
        translation_x.change(apply_transform, inputs, image_output)
        translation_y.change(apply_transform, inputs, image_output)
        flip_horizontal.change(apply_transform, inputs, image_output)

    return demo

if __name__=="__main__":
    # 启动Gradio界面
    interactive_transform().launch()