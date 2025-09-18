import os
import math
import numpy as np
import pandas as pd
import joblib
from matplotlib import pyplot as plt
from tqdm import tqdm
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from einops import rearrange, repeat
import matplotlib.ticker as mticker
from scipy.signal import savgol_filter
# -----------------------------
# 数据集
# -----------------------------
class TrajectoryDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# -----------------------------
# 时间嵌入
# -----------------------------
def daily_time_embedding(times, d_day=4, seconds_in_day=24*3600):
    times = np.array(times).reshape(-1,1)
    N = len(times)
    embedding = np.zeros((N,d_day))
    time_in_day = (times % seconds_in_day)/seconds_in_day
    for i in range(d_day//2):
        freq = 2*np.pi*(i+1)
        embedding[:,2*i] = np.sin(freq*time_in_day[:,0])
        embedding[:,2*i+1] = np.cos(freq*time_in_day[:,0])
    return embedding

# -----------------------------
# 构造序列
# -----------------------------
from tqdm import tqdm
import numpy as np
from scipy.signal import savgol_filter

def create_sequences_xy(df, window_size, future_steps, stride=2, d_time=4,
                        max_jump=20, max_speed=50, min_speed=0.5):
    """
    df: 包含列 ['Time','Vehicle_ID','Local_X','Local_Y','Speed']
    window_size: 输入序列长度
    future_steps: 输出序列长度
    stride: 滑动步长
    d_time: 日时间嵌入长度（暂未用）
    max_jump: 判断异常跳跃的阈值
    max_speed: 最大速度阈值
    min_speed: 最小速度阈值
    """
    X_seq, Y_seq = [], []

    for vehicle_id, group in tqdm(df.groupby('Vehicle_ID'), desc="Processing vehicles"):
        group = group.sort_values('Time').reset_index(drop=True)

        # 计算位移
        group['dx'] = group['Local_X'].diff().fillna(0)
        group['dy'] = group['Local_Y'].diff().fillna(0)
        group['jump'] = np.sqrt(group['dx']**2 + group['dy']**2)

        # 如果有异常跳跃点，整条轨迹丢弃
        if (group['jump'] > max_jump).any():
            continue

        # 速度分量
        group['SpeedX'] = group['dx']
        group['SpeedY'] = group['dy']

        # 前向填充缺失值
        group['SpeedX'] = group['SpeedX'].bfill()
        group['SpeedY'] = group['SpeedY'].bfill()

        # 航向角
        group['Heading'] = np.arctan2(group['SpeedY'], group['SpeedX'])
        group['Heading_sin'] = np.sin(group['Heading'])
        group['Heading_cos'] = np.cos(group['Heading'])

        # -------------------------------
        # 构建输入输出序列
        # -------------------------------
        traj_input = np.hstack([
            group[['Local_X', 'Local_Y']].values,
            group[['Heading_sin']].values
        ])
        traj_output = group[['Local_X', 'Local_Y']].values

        traj_len = len(traj_input)
        if traj_len < window_size + future_steps:
            continue

        for i in range(0, traj_len - window_size - future_steps + 1, stride):
            if random.random() > 0.2:  # 随机抽样 20% 样本
                continue
            X_window = traj_input[i:i+window_size].astype(np.float32)
            Y_window = traj_output[i+window_size:i+window_size+future_steps].astype(np.float32)

            if X_window.shape[0] == window_size and Y_window.shape[0] == future_steps:
                X_seq.append(X_window)
                Y_seq.append(Y_window)

    return np.array(X_seq), np.array(Y_seq)


# -----------------------------
# Mamba相关
# -----------------------------
class ModelArgs:
    def __init__(self,d_model=64,n_layer=4,d_state=16,expand=2,dt_rank='auto',d_conv=4,conv_bias=True,bias=False):
        self.d_model=d_model
        self.n_layer=n_layer
        self.d_state=d_state
        self.expand=expand
        self.dt_rank=dt_rank
        self.d_conv=d_conv
        self.conv_bias=conv_bias
        self.bias=bias
        self.d_inner = int(self.expand*self.d_model)
        if self.dt_rank=='auto':
            self.dt_rank = math.ceil(self.d_model/16)

class RMSNorm(nn.Module):
    def __init__(self,d_model,eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self,x):
        return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)*self.weight

class MambaBlock(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.args=args
        self.in_proj = nn.Linear(args.d_model,args.d_inner*2,bias=args.bias)
        self.conv1d = nn.Conv1d(args.d_inner,args.d_inner,kernel_size=args.d_conv,bias=args.conv_bias,
                                groups=args.d_inner,padding=args.d_conv-1)
        self.x_proj = nn.Linear(args.d_inner,args.dt_rank + args.d_state*2,bias=False)
        self.dt_proj = nn.Linear(args.dt_rank,args.d_inner,bias=True)
        A = repeat(torch.arange(1,args.d_state+1),'n -> d n',d=args.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(args.d_inner))
        self.out_proj = nn.Linear(args.d_inner,args.d_model,bias=args.bias)
    def forward(self,x):
        b,l,d = x.shape
        x_and_res = self.in_proj(x)
        x,res = x_and_res.split([self.args.d_inner,self.args.d_inner],dim=-1)
        x = rearrange(x,'b l d -> b d l')
        x = self.conv1d(x)[:,:,:l]
        x = rearrange(x,'b d l -> b l d')
        x = F.silu(x)
        y = self.ssm(x)
        y = y*F.silu(res)
        return self.out_proj(y)
    def ssm(self,x):
        d_in,n = self.A_log.shape
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        x_dbl = self.x_proj(x)
        delta,B,C = x_dbl.split([self.args.dt_rank,n,n],dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        y = self.selective_scan(x,delta,A,B,C,D)
        return y
    def selective_scan(self,u,dt,A,B,C,D):
        dA = torch.einsum('bld,dn->bldn',dt,A)
        dB_u = torch.einsum('bld,bld,bln->bldn',dt,u,B)
        dA_cumsum = F.pad(dA[:,1:],(0,0,0,0,0,1)).flip(1).cumsum(1).exp().flip(1)
        x = dB_u*dA_cumsum
        x = x.cumsum(1)/(dA_cumsum+1e-12)
        y = torch.einsum('bldn,bln->bld',x,C)
        return y + u*D

class ResidualBlock(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.mixer = MambaBlock(args)
        self.norm = RMSNorm(args.d_model)
    def forward(self,x):
        return self.mixer(self.norm(x)) + x

# -----------------------------
# Mamba Trajectory + TimeDistributed MLP
# -----------------------------
class MambaTrajectoryModel_AllSteps(nn.Module):
    def __init__(self,future_steps=5,d_model=64,n_layer=2):
        super().__init__()
        self.future_steps = future_steps
        self.args = ModelArgs(d_model=d_model,n_layer=n_layer)
        self.input_proj = nn.Linear(3,d_model)
        self.layers = nn.ModuleList([ResidualBlock(self.args) for _ in range(n_layer)])
        self.norm_f = RMSNorm(d_model)
        self.output_mlp = nn.Linear(d_model,2)  # TimeDistributed MLP
        self.decoder = nn.Linear(d_model, future_steps * 2)
    def forward(self,x):
        # x: [B,T,4]
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        # 对每个时间步输出 [B,T,D] -> [B,T,2]
        x_last = x[:, -1]  # 只用最后时间步的特征预测未来轨迹
        out = self.decoder(x_last)
        return out.view(-1, self.future_steps, 2)

# -----------------------------
# ADE 损失
# -----------------------------
def ADE_loss(pred,target):
    return torch.mean(torch.norm(pred-target,dim=-1))

# -----------------------------
# 主训练流程
# -----------------------------
if __name__=='__main__':
    window_size = 32
    future_steps = 5
    batch_size = 32
    num_epochs = 5
    lr = 1e-4
    model_path = "trajectory_model_mamba_allsteps_smooth.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 读取数据
    df_list=[]
    for chunk in tqdm(pd.read_csv("filtered_cropped_trajectory.txt",sep='\s+',header=None,
                                  names=['Time','Vehicle_ID','Local_X','Local_Y','Speed'],
                                  chunksize=100000),desc="Reading CSV"):
        df_list.append(chunk)
    df = pd.concat(df_list,ignore_index=True)
    cleaned_df_list = []

    for vehicle_id, group in tqdm(df.groupby('Vehicle_ID'), desc="Cleaning vehicles"):
        group = group.sort_values('Time').reset_index(drop=True)
        if len(group) < 5:
            continue  # 跳过太短的轨迹
        # 4. 滑动窗口平滑（Savitzky–Golay 滤波器）
        group[['Local_X', 'Local_Y']] = savgol_filter(group[['Local_X', 'Local_Y']],
                                                      window_length=5, polyorder=3, axis=0)

        cleaned_df_list.append(group)

    # 5. 合并所有车辆
    df_clean = pd.concat(cleaned_df_list, ignore_index=True)
    # 归一化
    scaler_x = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    df_clean['Local_X'] = scaler_x.fit_transform(df_clean['Local_X'].values.reshape(-1, 1))
    df_clean['Local_Y'] = scaler_y.fit_transform(df_clean['Local_Y'].values.reshape(-1, 1))

    joblib.dump(scaler_x, 'scaler_x.save')
    joblib.dump(scaler_y, 'scaler_y.save')
    # 构造序列
    if os.path.exists("processed_sequences_xy_noid_sm_cos.npz"):
        data = np.load("processed_sequences_xy_noid_sm_cos.npz")
        X_seq, Y_seq = data["X_seq"], data["Y_seq"]
    else:
        X_seq, Y_seq = create_sequences_xy(df_clean, window_size, future_steps)
        np.savez_compressed("processed_sequences_xy_noid_sm_cos.npz", X_seq=X_seq, Y_seq=Y_seq)

    X_train,X_test,Y_train,Y_test = train_test_split(X_seq,Y_seq,test_size=0.2,random_state=42,shuffle=True)
    train_loader = DataLoader(TrajectoryDataset(X_train,Y_train),batch_size=batch_size,shuffle=True)
    test_loader = DataLoader(TrajectoryDataset(X_test,Y_test),batch_size=batch_size)

    # 模型
    model = MambaTrajectoryModel_AllSteps(future_steps=future_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)

    # 训练

    # 训练
    criterion = nn.MSELoss()  # 定义 MSE Loss

    best_loss = float("inf")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        # tqdm 包装 train_loader，显示进度
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for X_batch, Y_batch in pbar:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)

            # 损失改成 MSE
            loss = criterion(pred, Y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"batch_loss": loss.item()})  # 每个batch的loss

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{num_epochs} - Train MSE Loss: {avg_loss:.6f}")
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for X_batch, Y_batch in test_loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, Y_batch)
                test_loss += loss.item()

        avg_test_loss = test_loss / len(test_loader)
        print(f"Epoch {epoch + 1}/{num_epochs} - Test MSE Loss: {avg_test_loss:.6f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_path)
            print("保存最佳模型")
    # 预测
    model.load_state_dict(torch.load(model_path))
    model.eval()
    all_preds,all_labels,all_Xhist=[],[],[]
    with torch.no_grad():
        for X_batch,Y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(Y_batch.numpy())
            all_Xhist.append(X_batch.cpu().numpy())
    Y_pred_real = np.concatenate(all_preds,axis=0)
    Y_test_real = np.concatenate(all_labels,axis=0)
    X_test_hist_norm = np.concatenate(all_Xhist, axis=0)

    # 反归一化
    for i in range(future_steps):
        Y_pred_real[:,i,0] = scaler_x.inverse_transform(Y_pred_real[:,i,0].reshape(-1,1)).flatten()
        Y_pred_real[:,i,1] = scaler_y.inverse_transform(Y_pred_real[:,i,1].reshape(-1,1)).flatten()
        Y_test_real[:,i,0] = scaler_x.inverse_transform(Y_test_real[:,i,0].reshape(-1,1)).flatten()
        Y_test_real[:,i,1] = scaler_y.inverse_transform(Y_test_real[:,i,1].reshape(-1,1)).flatten()
    X_test_real = X_test_hist_norm.copy()
    for i in range(window_size):
        X_test_real[:, i, 0] = scaler_x.inverse_transform(X_test_hist_norm[:, i, 0].reshape(-1, 1)).flatten()
        X_test_real[:, i, 1] = scaler_y.inverse_transform(X_test_hist_norm[:, i, 1].reshape(-1, 1)).flatten()
    # ADE/FDE
    errors = np.linalg.norm(Y_pred_real-Y_test_real,axis=2)
    ADE = np.mean(errors)
    FDE = np.mean(errors[:,-1])
    sample_ADE = np.mean(errors, axis=1)
    sample_FDE = errors[:, -1]
    print("ADE/FDE 结果：")
    print("total ADE")
    print(f"ADE: {ADE:.4f}")
    print(f"FDE: {FDE:.4f}")
    for i, ade in enumerate(sample_ADE):
        print(f"Sample {i} - ADE: {ade:.4f}, FDE: {sample_ADE[i]:.4f}")
    print(f"ADE: {ADE:.4f}, FDE: {FDE:.4f}")
    results = []

    for i, ade in enumerate(sample_ADE):
        results.append({
            "Sample": i,
            "ADE": sample_ADE[i],
            "FDE": sample_FDE[i]  # 注意这里不能再用 sample_ADE[i] 了
        })

    # 加上整体 ADE/FDE
    results.append({
        "Sample": "Overall",
        "ADE": ADE,
        "FDE": FDE
    })

    # 存到 CSV
    df = pd.DataFrame(results)
    df.to_csv("metrics_results.csv", index=False)
    os.makedirs("plots_with_speed", exist_ok=True)
    idx_large_ADE = [i for i, ade in enumerate(sample_ADE) if ade > 30]

    print(f"共有 {len(idx_large_ADE)} 个样本 ADE > 30，将画出来")

    os.makedirs("plots_with_speed", exist_ok=True)

    for i in idx_large_ADE:
        plt.figure(figsize=(6, 4))
        plt.plot(X_test_real[i, :, 0], X_test_real[i, :, 1], 's-', color='gray', label='History')
        plt.plot(Y_test_real[i, :, 0], Y_test_real[i, :, 1], 'o-', color='blue', label='True Future')
        plt.plot(Y_pred_real[i, :, 0], Y_pred_real[i, :, 1], 'x--', color='red', label='Predicted Future')
        plt.title(f"Trajectory Prediction (Sample {i})\nADE={sample_ADE[i]:.2f}, FDE={sample_FDE[i]:.2f}")
        plt.xlabel("Local_X")
        plt.ylabel("Local_Y")
        plt.legend()
        plt.grid(True)

        ax = plt.gca()
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.xaxis.get_major_formatter().set_scientific(False)
        ax.xaxis.get_major_formatter().set_useOffset(False)

        # 保存图片
        plt.savefig(f"plots_with_speed/sample_{i}_ADE{sample_ADE[i]:.2f}.png", dpi=300, bbox_inches="tight")
        plt.close()