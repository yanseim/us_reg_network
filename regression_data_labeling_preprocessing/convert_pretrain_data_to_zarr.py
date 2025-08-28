import os
import zarr
import numpy as np
import torch
import pytorch3d.ops as torch3d_ops
import torchvision
from termcolor import cprint
import tqdm
from scipy.spatial.transform import Rotation as R
import copy
import cv2
import pytorch3d.transforms as pt

def preproces_image_crop(image):
    img_size = 256
    # 将图像转换为灰度图像
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 确保图像为 float32 类型
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    print(image.shape)
    image = image.unsqueeze(0)  # 添加通道维度，变为 1xHxW
    print(image.shape)
    exit()

    # 调整通道顺序 HxWxC -> CxHxW
    # image = image.permute(2, 0, 1)  # HxWxC -> CxHxW

    # 裁剪图像
    min_x, max_x = 100, 413
    min_y, max_y = 54, 335
    image = image[:, min_y:max_y, min_x:max_x]

    # 调整大小
    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    
    # 恢复通道顺序  HxWxC -> CxHxW 
    # image = image.permute(2, 0, 1) 
    image = image.cpu().numpy()
    return image

def extract_timestamp(file_path):
    # 提取文件名中的时间戳部分
    file_name = os.path.basename(file_path)
    time_str = file_name.split('_')[1]
    return int(time_str)

# 输入路径（包含.npy文件）
# expert_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/record_data/20250120'
# save_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/ultrasound_data.zarr'
expert_data_path = '/media/robotics/ST_16T/crq/data/record_data/0608regression'
save_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/data_0608_regression.zarr'
N = 5  # 采样间隔
T = 5
# 获取目录下所有子文件夹
subfolders = [os.path.join(expert_data_path, f) for f in os.listdir(expert_data_path) if os.path.isdir(os.path.join(expert_data_path, f))]
subfolders = sorted(subfolders)
print(subfolders)

# storage
total_count = 0
img_arrays = []
img2_arrays = []

state_arrays = []
state2_arrays = []
rotation_arrays = []

force_arrays = []
action_arrays = []
action2_arrays = []
action3_arrays = []

timestamp_arrays = []
episode_ends_arrays = []

label_arrays = []
distance_arrays = []

if os.path.exists(save_data_path):
    cprint('Data already exists at {}'.format(save_data_path), 'red')
    cprint("If you want to overwrite, delete the existing directory first.", "red")
    cprint("Do you want to overwrite? (y/n)", "red")
    user_input = 'y'
    # user_input = input()
    if user_input == 'y':
        cprint('Overwriting {}'.format(save_data_path), 'red')
        os.system('rm -rf {}'.format(save_data_path))
    else:
        cprint('Exiting', 'red')
        exit()
os.makedirs(save_data_path, exist_ok=True)

for i, subfolder in enumerate(subfolders):
    print(subfolder)
    # 遍历子文件夹里的 .npy 文件
    npy_files = [os.path.join(subfolder, f) for f in os.listdir(subfolder) if (f.endswith('.npy') and not f.startswith('annotations') and not f.startswith('labels'))]
    print(len(npy_files))
    npy_files = sorted(npy_files, key=extract_timestamp)  # 确保文件按时间顺序排列
    print(npy_files)
    
    # 加载 annotations 和 labels
    annotations_file = os.path.join(subfolder, 'annotations.npy')
    labels_file = os.path.join(subfolder, 'labels.npy')
    annotations = np.load(annotations_file)
    labels = np.load(labels_file)
    
    for k, npy_file in enumerate(npy_files):
        # if (k + sample) % N != 0:
        #     continue  # 每隔 N 个文件选择 1 个
        data_dict = np.load(npy_file, allow_pickle=True).item()
        # 查看data_dict的所有key
        # print(data_dict.keys())
        # exit()

        cprint(f'Processing {npy_file}', 'green')

        us_image = data_dict['image']
        us_image = preproces_image_crop(us_image)

        # label = data_dict['task_state']
        distance = annotations[k] if k < len(annotations) else None
        label = labels[k] if k < len(labels) else None
            
        img_arrays.append(us_image)
        distance_arrays.append(distance)
        label_arrays.append(label)

        

        

# 创建 zarr 文件
zarr_root = zarr.group(save_data_path)
zarr_data = zarr_root.create_group('data')
zarr_meta = zarr_root.create_group('meta')

# 将数据堆叠到数组中
img_arrays = np.stack(img_arrays, axis=0)
# if img_arrays.shape[1] == 3:  # make channel last
#     img_arrays = np.transpose(img_arrays, (0, 2, 3, 1))
# 假设 img 是形状为 [256, 84, 84, 3] 的张量
# img_arrays = np.transpose(img_arrays, (0, 3, 1, 2))
distance_arrays = np.array(distance_arrays, dtype=np.float32)
label_arrays = np.stack(label_arrays, axis=0)


compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
img_chunk_size = (100, img_arrays.shape[1], img_arrays.shape[2], img_arrays.shape[3])


# 将数据写入 zarr 文件
zarr_data.create_dataset('img', data=img_arrays, chunks=img_chunk_size, dtype='uint8', overwrite=True, compressor=compressor)
zarr_data.create_dataset('distance', data=distance_arrays, chunks=(100, ), dtype='float32', overwrite=True, compressor=compressor)
zarr_data.create_dataset('label', data=label_arrays, chunks=(100, ), dtype='uint8', overwrite=True, compressor=compressor)

# 打印输出
cprint(f'img shape: {img_arrays.shape}, range: [{np.min(img_arrays)}, {np.max(img_arrays)}]', 'green')
cprint(f'distance shape: {distance_arrays.shape}, range: [{np.min(distance_arrays)}, {np.max(distance_arrays)}]', 'green')
cprint(f'label shape: {label_arrays.shape}, range: [{np.min(label_arrays)}, {np.max(label_arrays)}]', 'green')
cprint(f'total_count: {total_count}', 'green')
cprint(f'Saved zarr file to {save_data_path}', 'green')