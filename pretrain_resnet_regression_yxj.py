import zarr
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, resnet34
from tqdm import tqdm
from torch.utils.data import random_split
import wandb
from torchvision.transforms import functional as TF

# 1. 读取 Zarr 数据
class ZarrDataset(Dataset):
    def __init__(self, zarr_path, transform=None, target_transform=None):
        self.zarr_root = zarr.open(zarr_path, mode='r')
        self.images = self.zarr_root['data/img']  # (N, C, H, W)
        print(f"Image shape: {self.images.shape}")
        self.labels = self.zarr_root['data/label']  # (N,) 0/1
        self.annotations = self.zarr_root['data/distance']  # (N,) 0-1 or nan
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]  # (C, H, W)
        label = self.labels[idx]
        annotation = self.annotations[idx]
        print(image[:10, :10, 0])  # 打印前10x10像素的值
        print(image.shape)  # 打印图像形状
        image = transforms.ToTensor()(image)  # 转换为 PyTorch Tensor(HxWxC->CxHxW),并归一化(也就是/255)
                # 如果用image = torch.tensor(image, dtype=torch.float32)，则没有归一化这步
        print(image[0, :10, :10])  # 打印前10x10像素的值
        print(image.shape) 
        label = torch.tensor(label, dtype=torch.float32)
        annotation = torch.tensor(annotation, dtype=torch.float32)
        if self.transform:
            print(image[0,:10, :10])  # 打印前10x10像素的值
            print(image.shape)  # 打印图像形状
            image = self.transform(image)
            print("Transformed image:", image[0,:10, :10])  # 打印转换后的前10x10像素的值
            exit()
        if self.target_transform:
            label, annotation = self.target_transform(label, annotation)
        return image, label, annotation

# 2. 数据预处理（确保适配 ResNet）
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet 需要 224x224 输入
    transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化
])

# 示例 target_transform
def target_transform(label, annotation):
    pass

# 3. 创建 DataLoader
# save_data_path = '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/data_for_pretrain.zarr'
zarr_path = "/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/data/data_0608_regression.zarr" 
dataset = ZarrDataset(zarr_path, transform=transform)
# 按 80% 训练，20% 验证拆分
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
# 创建 DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
print(f"训练样本: {train_size}, 验证样本: {val_size}")

# 4. 测试数据加载是否正确
sample_img, sample_label, sample_annotation = next(iter(train_loader))
print(f"Sample image shape: {sample_img.shape}, Label: {sample_label}, Distance: {sample_annotation}")

# img = sample_img[0].squeeze()
# label = sample_label[0]
# distance = sample_annotation[0]
# import matplotlib.pyplot as plt
# import numpy as np
# plt.imshow(img, cmap='gray')
# plt.show()
# print(f"Label: {label}")
# print(f"Distance: {distance}")

# exit()

# 5. 定义回归网络
class ResNetClsReg(nn.Module):
    def __init__(self, model_type='resnet18', weights=True):
        super().__init__()
        if model_type == 'resnet18':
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

# 6. 训练
num_epoches = 20
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = ResNetClsReg(model_type='resnet18', weights=True)
model.to(device)

cls_criterion = nn.BCEWithLogitsLoss()
reg_criterion = nn.MSELoss(reduction='none')
optimizer = optim.Adam(model.parameters(), lr=0.001)
alpha = 1.0  # 回归损失权重

num_epochs = 40
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

wandb.init(project='resnet-regression')
for epoch in range(num_epochs):
    model.train()
    train_cls_loss, train_reg_loss, train_total = 0.0, 0.0, 0

    # 训练
    for images, labels, annotations in tqdm(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        annotations = annotations.to(device)

        optimizer.zero_grad()
        cls_logits, reg_values = model(images)
        cls_logits = cls_logits.squeeze(1)
        reg_values = reg_values.squeeze(1)

        # 直接用labels（0或1），不需要labels[:, 1]
        cls_loss = cls_criterion(cls_logits, labels)

        # mask: 只对有颈动脉的样本计算回归损失
        valid_mask = (labels == 1) & (~torch.isnan(annotations))
        if valid_mask.sum() > 0:
            reg_loss = reg_criterion(reg_values[valid_mask], annotations[valid_mask])
            reg_loss = reg_loss.mean()
        else:
            reg_loss = torch.tensor(0.0, device=device)

        total_loss = cls_loss + alpha * reg_loss

        total_loss.backward()
        optimizer.step()

        train_cls_loss += cls_loss.item() * images.size(0)
        train_reg_loss += reg_loss.item() * images.size(0)
        train_total += images.size(0)

    train_cls_loss /= train_total
    train_reg_loss /= train_total

    print(f'Epoch {epoch+1}/{num_epochs}, Train Cls Loss: {train_cls_loss:.4f}, Train Reg Loss: {train_reg_loss:.4f}')
    wandb.log({'epoch': epoch+1, 'train_cls_loss': train_cls_loss, 'train_reg_loss': train_reg_loss})

    # 评估
    model.eval()
    val_cls_loss, val_reg_loss, val_total = 0.0, 0.0, 0
    accuracy = 0.0
    with torch.no_grad():
        for images, labels, annotations in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            annotations = annotations.to(device)

            cls_logits, reg_values = model(images)
            cls_logits = cls_logits.squeeze(1)
            reg_values = reg_values.squeeze(1)

            cls_loss = cls_criterion(cls_logits, labels)

            valid_mask = (labels == 1) & (~torch.isnan(annotations))
            if valid_mask.sum() > 0:
                reg_loss = reg_criterion(reg_values[valid_mask], annotations[valid_mask])
                reg_loss = reg_loss.mean()
            else:
                reg_loss = torch.tensor(0.0, device=device)

            val_cls_loss += cls_loss.item() * images.size(0)
            val_reg_loss += reg_loss.item() * images.size(0)
            val_total += images.size(0)
            # print("labels: ",labels.squeeze(0))
            # print("cls_logits: ",cls_logits.squeeze(0))
            # print("(torch.sigmoid(cls_logits) > 0.5) ",(torch.sigmoid(cls_logits) > 0.5).int() )
            # exit()
            accuracy += ((torch.sigmoid(cls_logits) > 0.5) == labels).float().mean().item()

    val_cls_loss /= val_total
    val_reg_loss /= val_total
    accuracy /= len(val_loader)

    print(f'Epoch {epoch+1}/{num_epochs}, Val Cls Loss: {val_cls_loss:.4f}, Val Reg Loss: {val_reg_loss:.4f}, Accuracy: {accuracy:.4f}')
    wandb.log({'epoch': epoch+1, 'val_cls_loss': val_cls_loss, 'val_reg_loss': val_reg_loss, 'accuracy': accuracy})

# 7. 保存模型
torch.save(model.state_dict(), '/home/robotics/crq/3D-Diffusion-Policy/3D-Diffusion-Policy/diffusion_policy_3d/utils/resnet_regression_yxj0728.pth')