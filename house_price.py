import pandas as pd                         #表格处理库
import torch                           #框架

#读取数据
train_csv=pd.read_csv('/kaggle/input/house-prices-advanced-regression-techniques/train.csv')
test_csv=pd.read_csv('/kaggle/input/house-prices-advanced-regression-techniques/test.csv')

#重点：神经网络去训练数据必须都是Tensor张量模型,iloc将标签值分裂出来,转出来的数据类型为float32因为要统一数据类型，训练集数据也要转为f
#loat32，float会提高预测精度，直接读出数据为一维，而训练集的数据为二维，所以用reshape将label数据变为二维
train_label=torch.tensor(train_csv.iloc[:,-1],dtype=torch.float32).reshape(-1,1)
#将训练集和测试集的数据整合在一块处理，这样的好处就是在后面预测的时候，test_csv里面还是str类标签，还的再处理一次数据，整合起来一次性处理好
#再分离训练集和测试集数据，将训练集的Id和SalePrice标签去除，而test集只需要去除Id标签
all_feature=pd.concat((train_csv.iloc[:,1:-1],test_csv.iloc[:,1:]))

#将数字类标签进行标准化操作，也叫归一化处理，这样方便神经网络计算，简化，避免梯度爆炸
number=all_feature.dtypes[all_feature.dtypes!='object'].index         #将数字类型标签索引提取出来，因为归一化只对数字进行处理，str类型不需要管，这也就是上面说的两步中的第一步
all_feature[number]=all_feature[number].apply(
        lambda x: (x-x.mean())/(x.std())                  #标准化，就是把数据值变小了，让其正态分布
)
#因为csv文件里面经常有数据缺失,将空缺的NaN补为0，否则NaN无法在网络中计算
all_feature[number]=all_feature[number].fillna(0)
#将标签为str类型转换为数字型,具体原理如下图
all_feature=pd.get_dummies(all_feature,dummy_na=True)
















