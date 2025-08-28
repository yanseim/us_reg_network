import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import functional as TF
import numpy as np
import cv2
import os
import torchvision
from tqdm import tqdm
import pdb

def print_red(text):
    print(f"\033[91m{text}\033[0m")

def print_green(text):
    print(f"\033[92m{text}\033[0m")

def print_yellow(text):
    print(f"\033[93m{text}\033[0m")

def preproces_image_crop(image):
    # img_size = 256
    img_size = 224

    # 确保图像为 float32 类型
    image = image.astype(np.float32)
    image = torch.from_numpy(image).cuda()
    
    # 调整通道顺序 HxWxC -> CxHxW
    image = image.permute(2, 0, 1)  # HxWxC -> CxHxW

    # 裁剪图像
    min_x, max_x = 100, 413
    min_y, max_y = 54, 335
    image = image[:, min_y:max_y, min_x:max_x]

    # 调整大小 (313, 281) -> (256, 256)?
    image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    
    # 恢复通道顺序 CxHxW -> HxWxC
    image = image.permute(1, 2, 0)  # CxHxW -> HxWxC
    
    # 转换为 numpy 数组并确保范围为 [0, 255]
    image = image.cpu().numpy()
    image = np.clip(image, 0, 255).astype(np.uint8)  # 确保范围和类型一致
    return image

class ResNetClsReg(nn.Module):
    def __init__(self, model_type='resnet18', pretrained=False):
        super().__init__()
        if model_type == 'resnet18':
            # 新写法，兼容 torchvision >= 0.13
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            self.resnet = resnet18(weights=weights)
            self.resnet.conv1 = nn.Conv2d(1, self.resnet.conv1.out_channels,
                                          kernel_size=self.resnet.conv1.kernel_size,
                                          stride=self.resnet.conv1.stride,
                                          padding=self.resnet.conv1.padding,
                                          bias=self.resnet.conv1.bias)
        else:
            raise ValueError("Unsupported model type")
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        self.cls_head = nn.Linear(in_features, 1)  # 分类输出
        self.reg_head = nn.Linear(in_features, 1)  # 回归输出

    def forward(self, x):
        feat = self.resnet(x)
        cls_logits = self.cls_head(feat)
        reg_value = self.reg_head(feat)
        return cls_logits, reg_value

def preprocess_image(img):
    # 读取图片并转为灰度
    # img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    # pdb.set_trace()  # 调试用，查看 img 的内容
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    img = torch.from_numpy(img).unsqueeze(0)  # [1, H, W]
    img = TF.resize(img, [224, 224])
    img = TF.normalize(img, [0.5], [0.5])
    img = img.unsqueeze(0)  # [1, 1, 224, 224]
    return img

def predict(img, model_path, device='cuda'):
    model = ResNetClsReg(model_type='resnet18', pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model.to(device)

    img = preprocess_image(img).to(device)
    with torch.no_grad():
        cls_logits, reg_value = model(img)
        cls_prob = torch.sigmoid(cls_logits).item()
        reg_value = reg_value.item()

    if cls_prob > 0.5:
        return 1,reg_value,cls_logits, reg_value
    else:
        return 0,reg_value,cls_logits, reg_value



if __name__ == "__main__":
    # 替换为你的图片路径
    image_path = "/media/robotics/ST_16T/Carotid_Rebuttal/visualise_eval/by_machine_rebuttal/Demos/JIAJINMING/20250429-1346/stage_1/0000_key-l_topkeys-['l', 'i', '5']_top3probs-[0.811, 0.181, 0.004]_stopprob-0.001_imgmean-0.2670908570289612_04.jpg"
    model_path = "3D-Diffusion-Policy/diffusion_policy_3d/utils/resnet_regression_yxj0728.pth"
    img = cv2.imread(image_path)
    print(f"Image shape: {img.shape}")
    img = torchvision.transforms.functional.resize(torch.from_numpy(img).cuda().permute(2,0,1), (256, 256))
    print(f"Resized image shape: {img.shape}")
    # 恢复通道顺序 CxHxW -> HxWxC
    img = img.permute(1, 2, 0)  # CxHxW -> HxWxC
    # 转换为 numpy 数组并确保范围为 [0, 255]
    img = img.cpu().numpy()
    img = np.clip(img, 0, 255).astype(np.uint8)  # 确保范围和类型一致

    img_with_line = img.copy()
    print(img.shape)
    pred_label, pred_distance,x,y= predict(img, model_path, device='cuda' if torch.cuda.is_available() else 'cpu')
    if pred_label:
        x_pos = int(pred_distance * img_with_line.shape[1])
        cv2.line(img_with_line, (x_pos, 0), (x_pos, img_with_line.shape[0]-1), (0, 255, 0), 2)
    else:
        pass
    print(f"Predicted Label: {pred_label}, Predicted Distance: {pred_distance:.2f}, x: {x}, y: {y}")
    cv2.imshow('US Image', img_with_line)
    cv2.waitKey(0)
    exit()


    processed_folder = '/media/robotics/ST_16T/crq/data/record_data/0608regression'
    processed_folder_visualized = processed_folder+'_testing'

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
            print_yellow("Created directory for testing images: " + subfolder_name)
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

            # 预处理裁剪图像
            us_image_preprocessed = preproces_image_crop(us_image)
            # print("us_image_preprocessed shape:", us_image_preprocessed.shape)

            pred_label, pred_dis,_,_ = predict(us_image_preprocessed, model_path, device='cuda' if torch.cuda.is_available() else 'cpu')

            # 绘制红色竖线
            img_with_line = us_image_preprocessed.copy()
            if pred_label:
                x_pos = int(pred_dis * img_with_line.shape[1])
                cv2.line(img_with_line, (x_pos, 0), (x_pos, img_with_line.shape[0]-1), (0, 255, 0), 2)
            else:
                pass

            # 在图像上绘制文字信息
            text1 = f"Predicted Result"
            text2 = f"Distance: {pred_dis:.2f}, Label: {pred_label}"
            cv2.putText(img_with_line, text1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(img_with_line, text2, (2, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # pdb.set_trace()  # 调试用，查看 state 的内容

            # 显示图像
            # cv2.imshow('US Image (Cropped)', img_with_line)
            visualized_file_name = os.path.basename(npy_file).replace('.npy', '.png')

            cv2.imwrite(os.path.join(processed_folder_visualized, subfolder[-8:], visualized_file_name), img_with_line)
            print_yellow(f"Saved the original visualized image: {visualized_file_name}")



    cv2.destroyAllWindows()