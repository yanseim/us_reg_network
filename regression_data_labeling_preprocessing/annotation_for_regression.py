'''
this script is used to annotate the ultrasound data for regression task.
It will display the ultrasound image and depth image, and allow the user to annotate the distance and label.
label shows whether the ultrasound image contains the desired content or not.

'''
import os
# import zarr
import numpy as np
import torch
import pytorch3d.ops as torch3d_ops
import torchvision
from termcolor import cprint
import tqdm
from scipy.spatial.transform import Rotation as R
import copy
import cv2
import shutil
from datetime import datetime

def preproces_image_gray(image):
    img_size = 252
    
    # 将图像转换为灰度图像
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    image = image.unsqueeze(0)  # 添加通道维度，变为 1xHxW

    min_x, max_x = 100, 480
    min_y, max_y = 50, 330

    image = image[:, min_y:max_y, min_x:max_x]

    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    image = image.permute(1, 2, 0) # 4xHxW -> HxWx4
    image = image.cpu().numpy()
    return image

def preproces_image_crop(image):
    img_size = 256
    
    # 确保图像为 float32 类型
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    
    # 调整通道顺序 HxWxC -> CxHxW
    image = image.permute(2, 0, 1)  # HxWxC -> CxHxW

    # 裁剪图像
    min_x, max_x = 100, 413
    min_y, max_y = 54, 335
    image = image[:, min_y:max_y, min_x:max_x]

    # 调整大小
    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    
    # 恢复通道顺序 CxHxW -> HxWxC
    image = image.permute(1, 2, 0)  # CxHxW -> HxWxC
    
    # 转换为 numpy 数组并确保范围为 [0, 255]
    image = image.cpu().numpy()
    image = np.clip(image, 0, 255).astype(np.uint8)  # 确保范围和类型一致
    return image

def preproces_image0(image):
    img_size = 84
    
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    image = image.permute(2, 0, 1) # HxWx4 -> 4xHxW
    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    image = image.permute(1, 2, 0) # 4xHxW -> HxWx4
    image = image.cpu().numpy()
    return image

def preproces_image2(image):
    img_size = 64
       
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    image = image.permute(2, 0, 1) # HxWx4 -> 4xHxW


    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    image = image.permute(1, 2, 0) # 4xHxW -> HxWx4
    image = image.cpu().numpy()
    return image

def apply_depth_mask(depth_image, min_depth, max_depth):
    """
    对深度图像应用掩码，只保留在指定阈值范围内的像素值
    :param depth_image: 深度图像
    :param min_depth: 最小深度阈值
    :param max_depth: 最大深度阈值
    :return: 应用掩码后的深度图像
    """
    mask = (depth_image >= min_depth) & (depth_image <= max_depth)
    masked_depth_image = np.where(mask, depth_image, 0)
    return masked_depth_image

def remove_red_color(depth_colormap):
    """
    去除深度图像中的红色部分
    :param depth_colormap: 深度图像的彩色映射
    :return: 去除红色部分后的深度图像
    """
    # 定义红色的范围
    lower_red = np.array([0, 0, 100])
    upper_red = np.array([50, 50, 255])

    # 创建掩码，去除红色部分
    mask = cv2.inRange(depth_colormap, lower_red, upper_red)
    depth_colormap[mask != 0] = [0, 0, 0]

    return depth_colormap

def apply_mask(depth_image, combined_image, min_depth, max_depth):
    """
    对深度图像应用掩码，只保留在指定阈值范围内的像素值，并应用到组合图像上
    :param depth_image: 深度图像
    :param combined_image: 组合图像
    :param min_depth: 最小深度阈值
    :param max_depth: 最大深度阈值
    :return: 应用掩码后的组合图像
    """
    mask = (depth_image >= min_depth) & (depth_image <= max_depth)
    mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2)  # 扩展 mask 以匹配 combined_image 的形状
    masked_image = np.where(mask, combined_image, 0)
    return masked_image

def extract_timestamp(file_path):
    # 提取文件名中的时间戳部分
    file_name = os.path.basename(file_path)
    time_str = file_name.split('_')[1]
    return int(time_str)

# 输入路径（包含.npy文件）
# expert_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/record_data/20250223'
# save_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/ultrasound_data.zarr'
expert_data_path = '/media/robotics/ST_16T/crq/data/record_data/0301'
# save_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/ultrasound_data_2cam.zarr'

# 获取当前时间并格式化为字符串
current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
processed_folder = f'/media/robotics/ST_16T/crq/data/record_data/0608regression_{current_time}'
os.makedirs(processed_folder, exist_ok=True)


# 获取目录下所有子文件夹
subfolders = [os.path.join(expert_data_path, f) for f in os.listdir(expert_data_path) if os.path.isdir(os.path.join(expert_data_path, f))]
subfolders = sorted(subfolders)



pause = False
current_subfolder_index = 0
flag_switch = False
annotations = []
labels = []
next_file = False
distance = -1
label = 0
def mouse_callback(event, x, y, flags, param):
    global distance, label, next_file
    if event == cv2.EVENT_LBUTTONDOWN:
        # 计算横坐标占图片宽度的比例
        distance = x / 256  # 图片已被 resize 为 256x256
        label = 1
        print(f"Updated distance (ratio): {distance:.2f}")
        next_file = True

# while current_subfolder_index < len(subfolders):
#     subfolder = subfolders[current_subfolder_index]
count = 0
for subfolder in subfolders:
    if count < 2:
        count += 1
        continue 
    print(subfolder)
    npy_files = [os.path.join(subfolder, f) for f in os.listdir(subfolder) if f.endswith('.npy')]
    print(len(npy_files))
    npy_files = sorted(npy_files, key=lambda x: os.path.getmtime(x))
    annotations = []
    for k, npy_file in enumerate(npy_files):
        data_dict = np.load(npy_file, allow_pickle=True).item()

        cprint(f'Processing {npy_file}', 'green')

        timestamp = data_dict['timestamp']
        us_image = data_dict['image']
        print(us_image.shape)
        realsense_image = data_dict['image2']
        depth_image = data_dict['depth']
        combined_image = data_dict['combined_image']

        # 预处理图像
        # us_image_preprocessed = preproces_image1(us_image)
        us_image_preprocessed = preproces_image_crop(us_image)

        # 计算并输出深度图像中的最大和最小深度
        max_depth_value = np.max(depth_image)
        min_depth_value = np.min(depth_image)  # 忽略掩码中的零值
        # print(f"Max depth: {max_depth_value}, Min depth: {min_depth_value}")

        min_depth = 1
        max_depth = max_depth_value * 0.1
        depth_image = apply_depth_mask(depth_image, min_depth, max_depth)

        realsense_image = apply_mask(depth_image, realsense_image, min_depth, max_depth)

        # 将深度图像归一化到0-255范围
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

        # 显示图像
        cv2.imshow('Depth Image', depth_colormap)
        cv2.imshow('Original US Image', us_image)
        cv2.imshow('US Image', us_image_preprocessed)

        # 设置鼠标回调函数
        cv2.setMouseCallback('US Image', mouse_callback, us_image_preprocessed)

        # 等待键盘事件
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # 空格键暂停/继续
                pause = not pause
                if not pause:
                    break
            elif key == 27:  # ESC 键退出
                cv2.destroyAllWindows()
                exit()
            elif key == 83 or key == ord('d'):  # 右箭头键或 'd' 键进入下一个子文件夹
                # current_subfolder_index += 1
                # print(f"Switching to next subfolder: {subfolders[current_subfolder_index]}")
                processed_subfolder = os.path.join(processed_folder, os.path.basename(subfolder))
                
                os.makedirs(processed_subfolder, exist_ok=True)
                for processed_file in npy_files[:k+1]:
                    shutil.copy(processed_file, processed_subfolder)
                print(k)
                # 存储标注数据
                annotations_filename = os.path.join(processed_subfolder, 'annotations.npy')
                np.save(annotations_filename, annotations)
                print(f"Saved annotations:{len(annotations)}, {annotations_filename}")
                labels_filename = os.path.join(processed_subfolder, 'labels.npy')
                np.save(labels_filename, labels)
                print(f"Saved labels: {labels_filename}")
                
                flag_switch = True
                break
            elif key == ord('f'):  # 'f' 键表示图像中没有想要的内容
                distance = -1
                label = 0
                print("Annotated as no desired content")
                next_file = True
                
            if next_file:
                next_file = False
                break
        
        annotations.append(distance)
        labels.append(label)
        print(label)
        print(f"Annotated distance: {distance}")

        if flag_switch:
            flag_switch = False
            break
    processed_subfolder = os.path.join(processed_folder, os.path.basename(subfolder))
                
    os.makedirs(processed_subfolder, exist_ok=True)
    for processed_file in npy_files[:k+1]:
        shutil.copy(processed_file, processed_subfolder)
    print(k)
    # 存储标注数据
    annotations_filename = os.path.join(processed_subfolder, 'annotations.npy')
    np.save(annotations_filename, annotations)
    print(f"Saved annotations:{len(annotations)}, {annotations_filename}")
    labels_filename = os.path.join(processed_subfolder, 'labels.npy')
    np.save(labels_filename, labels)
    print(f"Saved labels: {labels_filename}")

cv2.destroyAllWindows()

