#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创新3: 就诊轨迹序列建模 (Transformer)
- 按 person_id 分组、时间排序成就诊序列
- Transformer Encoder 建模就诊路径
- 产出: ①下次就诊病种预测 ②异常轨迹检测
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data/ml")
MODEL_DIR = os.path.join(BASE_DIR, "python/sequence")
os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================
# 1. 构建就诊序列
# ============================================================

def build_sequences():
    print("=" * 60)
    print("构建患者就诊序列")
    print("=" * 60)

    df = pd.read_csv(os.path.join(DATA_DIR, "visit_aggregation.csv"))
    df['visit_date'] = pd.to_datetime(df['visit_date'], errors='coerce')
    df = df.sort_values(['person_id', 'visit_date'])

    # 编码类别特征
    le_diag = LabelEncoder()
    le_dept = LabelEncoder()
    le_hosp = LabelEncoder()
    le_type = LabelEncoder()

    df['diag_enc'] = le_diag.fit_transform(df['diagnosis'].fillna('未知'))
    df['dept_enc'] = le_dept.fit_transform(df['department'].fillna('未知'))
    df['hosp_enc'] = le_hosp.fit_transform(df['hospital'].fillna('未知'))
    df['type_enc'] = le_type.fit_transform(df['visit_type'].fillna('未知'))

    # 费用档位 (0-4)
    df['cost_rank'] = pd.qcut(df['total_amount'].fillna(0), 5, labels=False, duplicates='drop')
    df['cost_rank'] = df['cost_rank'].fillna(0).astype(int)

    # 按 person_id 构建序列
    sequences = []
    person_ids = []
    anomaly_scores = []

    for pid, group in df.groupby('person_id'):
        if len(group) < 2:
            continue

        group = group.sort_values('visit_date')
        seq = []

        for _, row in group.iterrows():
            feat = [
                row['diag_enc'],
                row['dept_enc'],
                row['hosp_enc'],
                row['type_enc'],
                row['cost_rank'],
                row['age'] / 100.0,
                row['reimbursement_rate'] / 100.0 if pd.notna(row['reimbursement_rate']) else 0.5
            ]
            seq.append(feat)

        if len(seq) >= 2:
            sequences.append(seq)
            person_ids.append(pid)

            # 异常检测: 短时间内跨多家医院开同类药
            anomaly_score = detect_anomaly(group)
            anomaly_scores.append(anomaly_score)

    print(f"患者总数: {len(df['person_id'].unique())}")
    print(f"有效序列数: {len(sequences)} (至少2次就诊)")
    print(f"诊断种类: {len(le_diag.classes_)}")
    print(f"科室种类: {len(le_dept.classes_)}")

    # 序列长度分布
    seq_lens = [len(s) for s in sequences]
    print(f"序列长度: min={min(seq_lens)}, max={max(seq_lens)}, avg={np.mean(seq_lens):.1f}")

    # 保存编码器
    for name, le in [('diagnosis', le_diag), ('department', le_dept),
                     ('hospital', le_hosp), ('visit_type', le_type)]:
        joblib.dump(le, os.path.join(MODEL_DIR, f"le_{name}.pkl"))

    # 保存异常检测结果
    anomaly_df = pd.DataFrame({
        'person_id': person_ids,
        'anomaly_score': anomaly_scores
    })
    anomaly_df = anomaly_df.sort_values('anomaly_score', ascending=False)
    anomaly_df.to_csv(os.path.join(MODEL_DIR, "anomaly_scores.csv"), index=False)
    print(f"\nTop 20 异常轨迹患者:")
    print(anomaly_df.head(20).to_string(index=False))

    return sequences, le_diag, le_dept, le_hosp, le_type, anomaly_df


def detect_anomaly(group):
    """
    异常检测: 短时间窗口内跨多家医院同类就诊
    Returns anomaly score (0-1, higher = more anomalous)
    """
    if len(group) < 2:
        return 0.0

    group = group.sort_values('visit_date')
    scores = []

    for i in range(len(group)):
        for j in range(i + 1, min(i + 5, len(group))):
            days_diff = (group.iloc[j]['visit_date'] - group.iloc[i]['visit_date']).days

            if days_diff < 0:
                continue

            score = 0.0
            # 7天内
            if days_diff <= 7:
                score += 0.3
            # 3天内
            if days_diff <= 3:
                score += 0.2

            # 不同医院
            if group.iloc[i]['hospital'] != group.iloc[j]['hospital']:
                score += 0.2
            # 同科室
            if group.iloc[i]['department'] == group.iloc[j]['department']:
                score += 0.15
            # 同诊断
            if group.iloc[i]['diagnosis'] == group.iloc[j]['diagnosis']:
                score += 0.15

            scores.append(score)

    return max(scores) if scores else 0.0


# ============================================================
# 2. Transformer 模型
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class PatientTrajectoryTransformer(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=3, num_classes=22, max_len=50, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len + 1)  # +1 for CLS token
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.fc = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size = x.size(0)
        x = self.input_proj(x)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        if mask is not None:
            # Add mask entry for CLS token (always 1 = not masked)
            mask = torch.cat([torch.ones(batch_size, 1, device=mask.device), mask], dim=1)

        x = self.pos_encoder(x)
        x = self.transformer(x, src_key_padding_mask=(mask == 0) if mask is not None else None)
        x = x[:, 0, :]  # CLS token output
        x = self.dropout(x)
        return self.fc(x)


class SequenceDataset(Dataset):
    def __init__(self, sequences, max_len=30):
        self.data = []
        self.max_len = max_len

        for seq in sequences:
            for i in range(1, len(seq)):
                history = seq[:i]
                target = seq[i][0]  # 预测下一个诊断

                # Padding
                padded = np.zeros((max_len, len(seq[0])))
                length = min(len(history), max_len)
                padded[:length] = np.array(history[-max_len:])

                self.data.append((padded, length, int(target)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x, length, y = self.data[idx]
        return torch.FloatTensor(x), length, torch.LongTensor([y])[0]


# ============================================================
# 3. 训练
# ============================================================

def train_model(sequences, le_diag):
    print("\n" + "=" * 60)
    print("训练 Transformer 就诊轨迹模型")
    print("=" * 60)

    # 划分训练/测试集
    train_seqs, test_seqs = train_test_split(sequences, test_size=0.2, random_state=42)

    train_dataset = SequenceDataset(train_seqs, max_len=30)
    test_dataset = SequenceDataset(test_seqs, max_len=30)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"训练样本: {len(train_dataset)}, 测试样本: {len(test_dataset)}")

    input_dim = len(sequences[0][0])
    num_classes = len(le_diag.classes_)

    model = PatientTrajectoryTransformer(
        input_dim=input_dim, d_model=128, nhead=4, num_layers=3,
        num_classes=num_classes, max_len=30, dropout=0.1
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    train_losses = []
    test_accs = []

    epochs = 30
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, lengths, y in train_loader:
            x, y = x.to(device), y.to(device)
            mask = torch.zeros(x.size(0), x.size(1), device=device)
            for i, l in enumerate(lengths):
                mask[i, :l] = 1

            optimizer.zero_grad()
            output = model(x, mask)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        # 评估
        if (epoch + 1) % 5 == 0:
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for x, lengths, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    mask = torch.zeros(x.size(0), x.size(1), device=device)
                    for i, l in enumerate(lengths):
                        mask[i, :l] = 1
                    output = model(x, mask)
                    all_preds.extend(output.argmax(1).cpu().numpy())
                    all_labels.extend(y.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            test_accs.append(acc)
            print(f"  Epoch {epoch+1:3d}: Loss={avg_loss:.4f}, Test Acc={acc:.4f}")

    final_acc = test_accs[-1] if test_accs else 0
    print(f"\n最终测试准确率: {final_acc:.4f}")

    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim,
        'num_classes': num_classes,
        'd_model': 128,
        'nhead': 4,
        'num_layers': 3,
    }, os.path.join(MODEL_DIR, "trajectory_transformer.pt"))
    print(f"模型已保存: trajectory_transformer.pt")

    # 训练曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax2.plot(range(5, epochs + 1, 5), test_accs)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Test Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "training_curve.png"), dpi=150)
    plt.close()

    return model


# ============================================================
# Main
# ============================================================

def main():
    sequences, le_diag, le_dept, le_hosp, le_type, anomaly_df = build_sequences()
    model = train_model(sequences, le_diag)

    print("\n" + "=" * 60)
    print("创新3 完成! 就诊轨迹序列建模")
    print(f"  模型: {MODEL_DIR}/trajectory_transformer.pt")
    print(f"  异常检测: {MODEL_DIR}/anomaly_scores.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()