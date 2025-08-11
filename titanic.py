import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 然后导入其他库
import pandas as pd
import torch
import numpy as np
import torch.nn as nn
from torch.optim import Adam
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
# 1. 加载数据
train_file = pd.read_csv("D:/浏览器下载/titanic/train.csv")
test_file = pd.read_csv("D:/浏览器下载/titanic/test.csv")


# 2. 数据预处理
def preprocess_data(df, is_train=True):
    df = df.copy()

    # 填充缺失值
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna('Missing')

    # 删除不需要的列
    df = df.drop(['Cabin', 'Ticket', 'Name'], axis=1, errors='ignore')

    # 如果是训练集，分离标签
    if is_train:
        labels = df['Survived']
        df = df.drop('Survived', axis=1)
    else:
        labels = None

    # 独热编码
    df = pd.get_dummies(df, columns=['Sex', 'Embarked'], dtype=float)

    return df, labels


# 预处理训练集和测试集
train_data, train_label = preprocess_data(train_file, is_train=True)
test_data, _ = preprocess_data(test_file, is_train=False)

# 确保训练集和测试集具有相同的列
# 添加测试集缺少的列（如果存在）
for col in train_data.columns:
    if col not in test_data.columns:
        test_data[col] = 0

# 按训练集的列顺序排序测试集
test_data = test_data[train_data.columns]

# 3. 转换为张量
train_tensor = torch.tensor(train_data.values, dtype=torch.float32)
test_tensor = torch.tensor(test_data.values, dtype=torch.float32)
train_label_tensor = torch.tensor(train_label.values, dtype=torch.float32).reshape(-1, 1)


# 4. 创建数据集
class TitanicDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx].squeeze()


# 创建数据加载器
dataset = TitanicDataset(train_tensor, train_label_tensor)
data_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 5. 定义模型
in_features = train_tensor.shape[1]


class TitanicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 二分类问题使用Sigmoid
        )

    def forward(self, x):
        return self.net(x)


# 6. 定义损失函数和优化器
model = TitanicModel()
criterion = nn.BCELoss()  # 二分类交叉熵损失
optimizer = Adam(model.parameters(), lr=0.001, weight_decay=0.0001)


# 7. 训练函数（修复了.item()错误）
def train(model, data_loader, num_epochs):
    train_losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for inputs, labels in data_loader:
            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs).squeeze()

            # 计算损失
            loss = criterion(outputs, labels)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # 计算平均损失
        avg_epoch_loss = epoch_loss / len(data_loader)
        train_losses.append(avg_epoch_loss)

        # 每10个epoch打印一次损失
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_epoch_loss:.4f}')

    return train_losses


# 8. 训练模型
loss_history = train(model, data_loader, num_epochs=100)

# 9. 绘制损失曲线
plt.figure(figsize=(10, 6))
plt.plot(loss_history)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# 10. 预测
model.eval()  # 设置为评估模式
with torch.no_grad():
    # 获取概率预测
    probabilities = model(test_tensor).squeeze().numpy()
    # 将概率转换为类别 (0或1)
    predictions = (probabilities > 0.5).astype(int)

# 11. 创建提交文件
submission = pd.DataFrame({
    'PassengerId': test_file['PassengerId'],
    'Survived': predictions
})
submission.to_csv("titanic_submission.csv", index=False)

print("Submission file created successfully!")