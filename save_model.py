import pandas as pd
import sys
print("当前Python路径：", sys.executable)  # 会输出类似 D:\stl_zst\python.exe
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle

# 设置输出右对齐，防止中文不对齐
pd.set_option('display.unicode.east_asian_width', True)

# 读取数据集，并将字符编码指定为gbk，防止中文报错
# 补充异常处理：防止文件路径错误
try:
    insurance_df = pd.read_csv('data/insurance-chinese.csv', encoding='gbk')
except FileNotFoundError:
    print("错误：未找到data/insurance-chinese.csv文件，请检查文件路径是否正确！")
    exit()

# 将医疗费用定义为目标输出变量
output = insurance_df['医疗费用']

# 使用年龄、性别、BMI、子女数量、是否吸烟、区域作为特征列
features = insurance_df[['年龄', '性别', 'BMI', '子女数量', '是否吸烟', '区域']]

# 对特征列进行独热编码
features = pd.get_dummies(features)

# 划分训练集和测试集：添加random_state保证结果可复现
x_train, x_test, y_train, y_test = train_test_split(
    features, output, train_size=0.8, random_state=42  # random_state固定随机种子
)

# 构建随机森林回归模型：指定参数让模型更可控
rfr = RandomForestRegressor(
    n_estimators=100,  # 决策树数量，默认100
    random_state=42,   # 固定随机种子，结果可复现
    n_jobs=-1          # 使用所有CPU核心加速训练
)

# 训练模型
rfr.fit(x_train, y_train)

# 预测并计算R²分数
y_pred = rfr.predict(x_test)
r2 = r2_score(y_test, y_pred)
print(f"模型的R²分数: {r2:.4f}")  # 保留4位小数，更易读

# 保存模型
with open('rfr_model.pkl', 'wb') as f: 
    pickle.dump(rfr, f)

print('保存成功，已生成rfr_model.pkl文件。')
