# us_reg_network

* 训regression的代码`pretrain_resnet_regression_yxj.py`
训出来的模型放在相同的位置
* 标数据相关
```
python regression_data_labeling_preprocessing/check_annotated_regression_data.py 
python regression_data_labeling_preprocessing/convert_pretrain_data_to_zarr.py 
```
训练
```
python pretrain_resnet_regression_yxj.py  
```
在训练集上测试训练结果
```
python test_trained_model.py 
```
* 发现对于超声图像，存成rgb和存成灰度图没两样
* 晚上把pytorch例程全部跑了一遍
* kc帮忙debug，发现图片预处理的时候，不应该归一化，而是直接喂给网络，之前训的过程是对的，就是test_trained_model.py写得不对，预处理方式和训的时候不一样
