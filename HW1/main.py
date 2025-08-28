import torch
import numpy as np
import pandas as pd
from ClassCode import My_Model, COVID19Dataset, select_feat, predict
from torch.utils.data import DataLoader

def main():
    # 加载训练好的模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 读取测试数据
    test_data = pd.read_csv('./covid.test.csv').values
    
    # 选择特征（需要和训练时保持一致）
    _, _, x_test, _, _ = select_feat(
        train_data=np.zeros((1, test_data.shape[1] + 1)),  # 占位符
        valid_data=np.zeros((1, test_data.shape[1] + 1)),  # 占位符
        test_set=test_data,
        select_all=True
    )
    
    # 创建测试数据集和数据加载器
    test_dataset = COVID19Dataset(x_test)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # 创建模型并加载训练好的权重
    model = My_Model(input_dim=x_test.shape[1]).to(device)
    model.load_state_dict(torch.load('./models/model.ckpt', map_location=device))
    
    # 进行预测
    predictions = predict(test_loader, model, device)
    
    # 保存预测结果
    results_df = pd.DataFrame({
        'id': range(len(predictions)),
        'tested_positive': predictions.flatten()
    })
    results_df.to_csv('./predictions.csv', index=False)
    
    print(f"预测完成！结果已保存到 predictions.csv")
    print(f"预测样本数量: {len(predictions)}")
    print(f"预测值范围: {predictions.min():.4f} - {predictions.max():.4f}")

if __name__ == "__main__":
    main()