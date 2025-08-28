import os
import numpy as np
import cv2
import torch
import torchvision
from tqdm import tqdm
import pdb

# 设置 processed_folder 路径
processed_folder = '/media/robotics/ST_16T/crq/data/record_data/0608regression'
processed_folder_visualized = processed_folder+'_visualized'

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

def print_red(text):
    print(f"\033[91m{text}\033[0m")

def print_green(text):
    print(f"\033[92m{text}\033[0m")

def print_yellow(text):
    print(f"\033[93m{text}\033[0m")

def mouse_callback(event, x, y, flags, state):
    if event == cv2.EVENT_LBUTTONDOWN:
        state['distance'] = x / 256
        state['label'] = 1
        print_red(f"CHANGE distance | label: {state['distance']:.2f} | {state['label']} !!!")
    if event == cv2.EVENT_RBUTTONDOWN:
        state['distance'] = 0.5 # 反正不会用
        state['label'] = 0
        print_red(f"CHANGE distance | label: {state['distance']:.2f} | {state['label']} !!!")


def main():
    # 遍历 processed_folder 下的子文件夹
    subfolders = [os.path.join(processed_folder, f) for f in os.listdir(processed_folder) if os.path.isdir(os.path.join(processed_folder, f))]
    subfolders = sorted(subfolders)

    state = {'distance': None, 'label': None}

    flag_no_change = True

    for subfolder in subfolders:
        print_green(f"Checking folder: {subfolder}")
        # 在processed_folder_visualized目录下创建一个同名subfolder用于保存img_with_line
        subfolder_name = os.path.join(processed_folder_visualized, os.path.basename(subfolder))
        if not os.path.exists(subfolder_name):
            os.makedirs(subfolder_name)
            print_yellow("Created directory for visualized images: " + subfolder_name)
        # 加载 annotations 和 labels
        annotations_file = os.path.join(subfolder, 'annotations.npy')
        labels_file = os.path.join(subfolder, 'labels.npy')
        
        if not os.path.exists(annotations_file) or not os.path.exists(labels_file):
            print_red(f"Missing annotations or labels in {subfolder}")
            continue
        
        annotations = np.load(annotations_file)
        labels = np.load(labels_file)
        
        # 获取以 .npy 结尾的文件
        img_npy_files = [os.path.join(subfolder, f) for f in os.listdir(subfolder) if f.endswith('.npy') and \
                     not f.startswith('annotations') and not f.startswith('labels')]
        # 按文件名中的数字排序
        img_npy_files = sorted(img_npy_files, key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
        # img_npy_files = sorted(img_npy_files, key=lambda x: os.path.getmtime(x))
        # print出img_npy_files的文件名，用空格分隔
        print_green("Image files in this folder: " + ' '.join(os.path.basename(f)[9:12] for f in img_npy_files))
        print("if the order is correct, you can click 'c' to change or 'n' to skip to the next image.\n\n")
        
        img_npy_files_num = len(img_npy_files)

        for i, npy_file in enumerate(tqdm(img_npy_files, desc="Images")):
            # 加载数据
            data_dict = np.load(npy_file, allow_pickle=True).item()
            us_image = data_dict['image']
            # print("us_image shape:", us_image.shape)
            

            # 获取对应的 distance 和 label
            state['distance'] = annotations[i] if i < len(annotations) else None
            state['label'] = labels[i] if i < len(labels) else None
            
            if ~state['label'] and np.isnan(state['distance']):
                annotations[i] = 0.5 # 反正不会用
                print_red(f"Setting annotations[{i}] to {state['distance']} because label is 0 and distance is NaN")

            # 预处理裁剪图像
            us_image_preprocessed = preproces_image_crop(us_image)
            # print("us_image_preprocessed shape:", us_image_preprocessed.shape)
            # exit()

            # 绘制红色竖线
            img_with_line = us_image_preprocessed.copy()
            if state['distance'] is not None and isinstance(state['distance'], (float, int)) and state['label']:
                x_pos = int(state['distance'] * img_with_line.shape[1])
                cv2.line(img_with_line, (x_pos, 0), (x_pos, img_with_line.shape[0]-1), (0, 255, 0), 2)
            else:
                pass

            # 在图像上绘制文字信息
            text = f"Distance: {state['distance']:.2f}, Label: {state['label']}"
            cv2.putText(img_with_line, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # pdb.set_trace()  # 调试用，查看 state 的内容

            # 显示图像
            cv2.imshow('US Image (Cropped)', img_with_line)
            cv2.setMouseCallback('US Image (Cropped)', mouse_callback, state)
            
            print(f"Now u r watching Image {i+1}/{img_npy_files_num} : {os.path.basename(npy_file)}")
            
            # 等待键盘事件
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == 27:  # 按 ESC 键退出
                    cv2.destroyAllWindows()
                    return
                elif key == ord('c'):  # 'c' 键表示修改当前标注
                    # cv2.destroyWindow('US Image (Cropped)')
                    print_red("Applying your CHANGE!!! distance | label: {distance:.2f} | {label} !!!")
                        # 如果是要改成没有颈动脉，就点击鼠标右键（见mouse_callback）
                        # 如果是要改成有颈动脉，就点击鼠标左键
                    img_with_line2 = us_image_preprocessed.copy()
                    if state['distance'] is not None and isinstance(state['distance'], (float, int)) and state['label']:
                        x_pos = int(state['distance'] * img_with_line2.shape[1])
                        cv2.line(img_with_line2, (x_pos, 0), (x_pos, img_with_line2.shape[0]-1), (0, 255, 0), 2)
                    else:
                        pass
                    text = f"Distance: {state['distance']:.2f}, Label: {state['label']}"
                    cv2.putText(img_with_line2, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.imshow('US Image (Cropped) CHANGED', img_with_line2)

                    if state['distance'] is not None:
                        annotations[i] = state['distance']
                    if state['label'] is not None:
                        labels[i] = state['label']
                    
                    print(f"Now u r watching the changed Image {i+1}/{img_npy_files_num} : {os.path.basename(npy_file)}")
                    flag_no_change = False
                    break

                elif key == ord('n'):  # 'n' 键跳到下一张图像                    
                    flag_no_change = True
                    break
            
            # 保存修改后的 annotations 和 labels
            np.save(annotations_file, annotations)
            np.save(labels_file, labels)
            print(f"Updated annotations and labels saved for {npy_file}\n\
                  Processed {i+1}/{img_npy_files_num} files in this folder")

            visualized_file_name = os.path.basename(npy_file).replace('.npy', '.png')
            if flag_no_change:
                cv2.imwrite(os.path.join(processed_folder_visualized, subfolder[-8:], visualized_file_name), img_with_line)
                print_yellow(f"Saved the original visualized image: {visualized_file_name}")
            else:
                cv2.imwrite(os.path.join(processed_folder_visualized, subfolder[-8:], visualized_file_name), img_with_line2)
                print_yellow(f"Saved the changed visualized image: {visualized_file_name}")


    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
