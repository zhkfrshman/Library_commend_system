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

# ---------- 可复现性：全局种子设置 ----------
def set_seed(seed: int):
    """设置 numpy, random, torch, CUDA 的随机种子以提高可复现性"""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # CuDNN 设置
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

# 默认种子（如需更改，在运行前修改此变量）
SEED = 38
set_seed(SEED)

# ============= 超参数配置 =============
EPOCHS = 37  
EMBED_DIM = 512
LR = 0.0005
ALPHA = 0.7         # GCN/内容塔 + ItemCF 融合比例
TOPK = 10
CONTENT_ALPHA = 0.485   # 内容塔占比
ITEMCF_ALPHA = 0.1    # ItemCF 融合占比
warmup_steps = 500
total_steps = EPOCHS * 400
NEG_SAMPLE = 4 # 每个正样本的负采样数

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 当前设备: {device}")

# ============= 读取数据 =============
inter = pd.read_csv('inter_preliminary.csv')
user = pd.read_csv('user.csv')
book = pd.read_csv('item.csv')

# 清洗与编码
inter = inter.dropna(subset=['user_id', 'book_id'])
user_encoder = LabelEncoder()
book_encoder = LabelEncoder()
inter['user_id'] = user_encoder.fit_transform(inter['user_id'])
inter['book_id'] = book_encoder.fit_transform(inter['book_id'])

num_users = inter['user_id'].nunique()
num_items_all = book['book_id'].nunique()

# ============= 划分训练集和测试集 (按时间) =============
inter['借阅时间'] = pd.to_datetime(inter['借阅时间'])
inter = inter.sort_values('借阅时间')
train_list = []
test_list = []

for u, group in inter.groupby('user_id'):
    if len(group) < 2:
        train_list.append(group)
        continue
    train_list.append(group.iloc[:-1])
    test_list.append(group.iloc[-1:])

train_df = pd.concat(train_list)
test_df = pd.concat(test_list)

# 用户→物品邻接字典 (训练集)
user_item_dict = train_df.groupby('user_id')['book_id'].apply(list).to_dict()

# ============= 内容特征矩阵============
book.fillna('unknown', inplace=True)
content_features = pd.get_dummies(book[['二级分类', '一级分类']], dummy_na=True)
item_feature_matrix = torch.tensor(content_features.values, dtype=torch.float32).to(device)

# ============= LightGCN 定义============
class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, user_item_dict, n_layers=3):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.n_layers = n_layers
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

        # 构建邻接矩阵
        rows, cols = [], []
        for u, items in user_item_dict.items():
            for i in items:
                rows += [u]
                cols += [i + n_users]
                rows += [i + n_users]
                cols += [u]
        indices = torch.tensor([rows, cols], dtype=torch.long)
        values = torch.ones(len(rows), dtype=torch.float32)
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

# ============= 内容塔 MLP ============
class ContentMLP(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, embed_dim)
        )

    def forward(self, x):
        return self.mlp(x)

# ============= 计算书籍热度（popularity） ============
item_popularity = train_df['book_id'].value_counts().to_dict()
for i in range(num_items_all):
    if i not in item_popularity:
        item_popularity[i] = 0

# ============= 融合模型 (GCN + 内容塔) ============
class HybridModel(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, item_features, user_item_dict):
        super().__init__()
        self.lightgcn = LightGCN(n_users, n_items, embed_dim, user_item_dict)
        self.content_tower = ContentMLP(item_features.shape[1], embed_dim)
        self.item_features = item_features

    def forward(self):
        user_emb, item_emb_cf = self.lightgcn()
        item_emb_content = self.content_tower(self.item_features)

        alpha_tensor = []
        for i in range(item_emb_cf.shape[0]):
            pop = item_popularity.get(i, 0)
            alpha_i = CONTENT_ALPHA / (1 + np.log1p(pop))
            alpha_tensor.append(alpha_i)
        alpha_tensor = torch.tensor(alpha_tensor, dtype=torch.float32, device=device).unsqueeze(1)

        item_emb_final = (1 - alpha_tensor) * item_emb_cf + alpha_tensor * item_emb_content
        return user_emb, item_emb_final

# ============= Warmup 调度器 ============
def lr_lambda(current_step):
    if current_step < warmup_steps:
        return float(current_step) / max(1, warmup_steps)
    return max(0.0, float(total_steps - current_step) / max(1, total_steps - warmup_steps))

# ============= BPR Loss ============
def bpr_loss(user_emb, item_emb, user, pos_item, neg_item):
    u_e = user_emb[user]
    i_e = item_emb[pos_item]
    j_e = item_emb[neg_item]
    pos_scores = torch.sum(u_e * i_e, dim=1)
    neg_scores = torch.sum(u_e * j_e, dim=1)
    return -torch.mean(F.logsigmoid(pos_scores - neg_scores))

# ============= 初始化模型 ============
model = HybridModel(num_users, num_items_all, EMBED_DIM, item_feature_matrix, user_item_dict).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = LambdaLR(optimizer, lr_lambda)

# ============= 采样器 ============
def sample_batch(batch_size=2048):
    total_users = list(user_item_dict.keys())
    users = random.choices(total_users, k=batch_size)
    pos_items, neg_items = [], []
    for u in users:
        pos = random.choice(user_item_dict[u])
        for _ in range(NEG_SAMPLE):
            while True:
                neg = random.randint(0, num_items_all - 1)
                if neg not in user_item_dict[u]:
                    break
            pos_items.append(pos)
            neg_items.append(neg)
    # 当 NEG_SAMPLE > 1 时，pos_items/neg_items 的长度为 batch_size * NEG_SAMPLE，
    # 需要把 users 扩展为相同长度以便后续一一对应
    users_tensor = torch.LongTensor(users)
    if NEG_SAMPLE > 1:
        users_tensor = users_tensor.repeat_interleave(NEG_SAMPLE)

    return (
        users_tensor.to(device),
        torch.LongTensor(pos_items).to(device),
        torch.LongTensor(neg_items).to(device)
    )

# ============= 训练循环 ============
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for _ in range(400):
        users, pos, neg = sample_batch()
        user_emb, item_emb = model()
        loss = bpr_loss(user_emb, item_emb, users, pos, neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss={total_loss/300:.4f} | LR={scheduler.get_last_lr()[0]:.6f}")

# ============= 构建 ItemCF 相似度 ============
item_user = train_df.groupby('book_id')['user_id'].apply(set).to_dict()
item_sim = {}
for i in item_user:
    for j in item_user:
        if i == j:
            continue
        inters = len(item_user[i] & item_user[j])
        if inters > 0:
            item_sim.setdefault(i, {})[j] = inters / np.sqrt(len(item_user[i]) * len(item_user[j]))

# ============= 推理阶段 (融合 ItemCF) ============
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
            for j in user_item_dict.get(u, []):
                sim_boost += item_sim[i].get(j, 0)
        # 融合 ItemCF 占比
        total_score = (1 - ITEMCF_ALPHA) * score_matrix[u, i].item() + ITEMCF_ALPHA * sim_boost
        enhanced.append((i, total_score))
    best_item = sorted(enhanced, key=lambda x: x[1], reverse=True)[0][0]
    results.append((u, best_item))

# ============= 保存 submission.csv ============
submission = pd.DataFrame({
    'user_id': user_encoder.inverse_transform([r[0] for r in results]),
    'book_id': book_encoder.inverse_transform([r[1] for r in results])
})
submission.to_csv('submission_3.csv', index=False)
print("✅ 推荐结果已保存到 submission_3.csv")
