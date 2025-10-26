import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import random
import os

# ============= 超参数配置 =============
EPOCHS = 15
EMBED_DIM = 512  # 可调
LR = 0.0005
ALPHA = 0.7
TOPK = 10
warmup_steps = 500
total_steps = EPOCHS * 300  # 每 epoch 训练 300 批
# ============= 自动检测设备 =============
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 当前设备: {device}")

# ============= 读取数据 =============
inter = pd.read_csv('inter_preliminary.csv')
user = pd.read_csv('user.csv')
book = pd.read_csv('item.csv')

# 基础清洗
inter = inter.dropna(subset=['user_id', 'book_id'])
user_encoder = LabelEncoder()
book_encoder = LabelEncoder()

inter['user_id'] = user_encoder.fit_transform(inter['user_id'])
inter['book_id'] = book_encoder.fit_transform(inter['book_id'])

num_users = inter['user_id'].nunique()
num_items = inter['book_id'].nunique()

# ============= 构建邻接表（用户-图书二分图） =============
user_item_dict = inter.groupby('user_id')['book_id'].apply(list).to_dict()

# ============= LightGCN 模型定义 =============
class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, n_layers=3):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.n_layers = n_layers
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

        # 构建稀疏邻接矩阵
        rows, cols = [], []
        for u, items in user_item_dict.items():
            for i in items:
                rows += [u]
                cols += [i + n_users]
                rows += [i + n_users]
                cols += [u]

        indices = torch.tensor([rows, cols], dtype=torch.long)
        values = torch.ones(len(rows), dtype=torch.float32)

        # 稀疏邻接矩阵放到 GPU
        self.A = torch.sparse_coo_tensor(
            indices, values, (n_users + n_items, n_users + n_items)
        ).coalesce().to(device)

    def forward(self):
        all_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        embs = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.A, all_emb)
            embs.append(all_emb)
        embs = torch.stack(embs, dim=1).mean(1)
        user_emb_final = embs[:num_users]
        item_emb_final = embs[num_users:]
        return user_emb_final, item_emb_final

# ============= 学习率调度器 =============
def lr_lambda(current_step):
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    return max(
        0.0,
        float(total_steps - current_step) / float(max(1, total_steps - warmup_steps))
    )
# ============= 训练阶段（BPR Loss） =============
def bpr_loss(user_emb, item_emb, user, pos_item, neg_item):
    u_e = user_emb[user]
    i_e = item_emb[pos_item]
    j_e = item_emb[neg_item]
    pos_scores = torch.sum(u_e * i_e, dim=1)
    neg_scores = torch.sum(u_e * j_e, dim=1)
    loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
    return loss


# 初始化模型与优化器
model = LightGCN(num_users, num_items, EMBED_DIM).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = LambdaLR(optimizer, lr_lambda)

# ============= 采样器（放 GPU） =============
def sample_batch(batch_size=2048):
    total_users = list(user_item_dict.keys())
    if len(total_users) < batch_size:
        users = random.choices(total_users, k=batch_size)
    else:
        users = random.sample(total_users, batch_size)

    pos_items, neg_items = [], []
    for u in users:
        pos = random.choice(user_item_dict[u])
        while True:
            neg = random.randint(0, num_items - 1)
            if neg not in user_item_dict[u]:
                break
        pos_items.append(pos)
        neg_items.append(neg)

    return (
        torch.LongTensor(users).to(device),
        torch.LongTensor(pos_items).to(device),
        torch.LongTensor(neg_items).to(device)
    )


# ============= 训练循环 =============
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for _ in range(300):  # 每 epoch 训练 300 批
        users, pos, neg = sample_batch()
        user_emb, item_emb = model()
        loss = bpr_loss(user_emb, item_emb, users, pos, neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        scheduler.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss={total_loss/300:.4f} | LR={scheduler.get_last_lr()[0]:.6f}")

# ============= ItemCF 候选补充 =============
item_user = inter.groupby('book_id')['user_id'].apply(set).to_dict()
item_sim = {}

for i in tqdm(item_user):
    for j in item_user:
        if i == j:
            continue
        inters = len(item_user[i] & item_user[j])
        if inters > 0:
            item_sim.setdefault(i, {})[j] = inters / np.sqrt(len(item_user[i]) * len(item_user[j]))

# ============= 推理阶段 =============
model.eval()
with torch.no_grad():
    user_emb, item_emb = model()
    score_matrix = torch.matmul(user_emb, item_emb.T)

results = []
for u in tqdm(range(num_users)):
    topk_items = torch.topk(score_matrix[u], TOPK).indices.tolist()
    enhanced = []
    for i in topk_items:
        sim_boost = 0
        if i in item_sim:
            for j in user_item_dict[u]:
                sim_boost += item_sim[i].get(j, 0)
        total_score = ALPHA * score_matrix[u, i].item() + (1 - ALPHA) * sim_boost
        enhanced.append((i, total_score))
    best_item = sorted(enhanced, key=lambda x: x[1], reverse=True)[0][0]
    results.append((u, best_item))

# ============= 保存结果 submission.csv =============
submission = pd.DataFrame({
    'user_id': user_encoder.inverse_transform([r[0] for r in results]),
    'book_id': book_encoder.inverse_transform([r[1] for r in results])
})
submission.to_csv('submission.csv', index=False)
print("✅ 推荐结果已保存到 submission.csv")