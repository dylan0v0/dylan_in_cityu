import pandas as pd                         #表格处理库
import torch
import numpy as np #框架
import torch.nn as nn
from sympy.stats.rv import probability
from torch.optim import Adam
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from torch.utils.data import Dataset, DataLoader
#%%
train_file=pd.read_csv("D:/浏览器下载/titanic/train.csv")
test_file=pd.read_csv("D:/浏览器下载/titanic/test.csv")
#%%

#%%

#%%
train_file.isnull().sum().sort_values(ascending=False)
#%%
train_file['Age']=train_file['Age'].fillna(train_file['Age'].mean())
#%%
train_data=train_file.drop(['Cabin','Ticket','Name','PassengerId'],axis=1,errors='ignore')
#%%
train_data['Embarked']=train_data['Embarked'].fillna('Missing')

#%%
test_data=test_file.drop(['Cabin','Name','Ticket','PassengerId'],axis=1,errors='ignore')
#%%
test_data['Age']=test_data['Age'].fillna(test_data['Age'].mean())
#%%
test_data['Fare']=test_data['Fare'].fillna(test_data['Fare'].median())


#%%

train_label=train_data['Survived']
train_data=train_data.drop('Survived',axis=1)
#%%

train_data=pd.get_dummies(train_data,columns=['Sex','Embarked'],dtype=float)
test_data=pd.get_dummies(test_data,columns=['Sex','Embarked'],dtype=float)

#%%
for col in train_data.columns:
    if col not in test_data.columns:
        test_data[col]=0.0

for col in test_data.columns:
    if col not in train_data.columns:
        test_data=test_data.drop(col,axis=1)
test_data = test_data[train_data.columns]
#%%
train_data=torch.tensor(train_data.values,dtype=torch.float32)
#%%
test_data=torch.tensor(test_data.values,dtype=torch.float32)
train_label=torch.tensor(train_label.values,dtype=torch.float).view(-1,1)

#%%
print(train_data.shape)
print(test_data.shape)
