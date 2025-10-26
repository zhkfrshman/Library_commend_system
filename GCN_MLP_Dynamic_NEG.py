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
ALPHA = 0.7
TOPK = 10   
CONTENT_ALPHA = 0.489     # 内容塔占比 #0.485
warmup_steps = 500
total_steps = EPOCHS * 400  # 每 epoch 训练 400 批
NEG_SAMPLE = 4  # 每个正样本的负采样数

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

# 用户→物品邻接字典
user_item_dict = inter.groupby('user_id')['book_id'].apply(list).to_dict()

# ============= 准备内容特征矩阵（用于 MLP） =============
book.fillna('unknown', inplace=True)
content_features = pd.get_dummies(
    book[['二级分类', '一级分类']], dummy_na=True
)
item_feature_matrix = torch.tensor(
    content_features.values, dtype=torch.float32
).to(device)
item_feature_dim = item_feature_matrix.shape[1]

# ============= LightGCN 定义 =============
class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, user_item_dict, n_layers=3):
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

# ============= 内容塔 (MLP) =============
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
# ============= 计算每本书的交互热度（popularity） =============
item_popularity = inter['book_id'].value_counts().to_dict()  # {item_id: 用户数}
# 没交互的冷启动书，热度设为 0
for i in range(num_items_all):
    if i not in item_popularity:
        item_popularity[i] = 0
# ============= 融合模型（双塔） =============
class HybridModel(nn.Module):
    def __init__(self, n_users, n_items, embed_dim, item_features, user_item_dict):
        super().__init__()
        self.lightgcn = LightGCN(n_users, n_items, embed_dim, user_item_dict)
        self.content_tower = ContentMLP(item_features.shape[1], embed_dim)
        self.item_features = item_features

    def forward(self):
        user_emb, item_emb_cf = self.lightgcn()
        item_emb_content = self.content_tower(self.item_features)
         # 动态 CONTENT_ALPHA
        alpha_tensor = []
        for i in range(item_emb_cf.shape[0]):
            pop = item_popularity.get(i, 0)
            alpha_i = CONTENT_ALPHA / (1 + np.log1p(pop))
            alpha_tensor.append(alpha_i)
        alpha_tensor = torch.tensor(alpha_tensor, dtype=torch.float32, device=device).unsqueeze(1)  # [num_items,1]

        item_emb_final = (1 - alpha_tensor) * item_emb_cf + alpha_tensor * item_emb_content
        return user_emb, item_emb_final

# ============= Warmup 调度器 =============
def lr_lambda(current_step):
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))

# ============= BPR Loss =============
def bpr_loss(user_emb, item_emb, user, pos_item, neg_item):
    u_e = user_emb[user]
    i_e = item_emb[pos_item]
    j_e = item_emb[neg_item]
    pos_scores = torch.sum(u_e * i_e, dim=1)
    neg_scores = torch.sum(u_e * j_e, dim=1)
    return -torch.mean(F.logsigmoid(pos_scores - neg_scores))

# ============= 初始化模型 =============
model = HybridModel(num_users, num_items_all, EMBED_DIM, item_feature_matrix, user_item_dict).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = LambdaLR(optimizer, lr_lambda)

# ============= 采样器 =============
def sample_batch(batch_size=2048):
    total_users = list(user_item_dict.keys())
    users = random.choices(total_users, k=batch_size)
    pos_items, neg_items, user_expanded = [], [], []
    for u in users:
        pos = random.choice(user_item_dict[u])
        for _ in range(NEG_SAMPLE):
            while True:
                neg = random.randint(0, num_items_all - 1)
                if neg not in user_item_dict[u]:
                    break
            pos_items.append(pos)
            neg_items.append(neg)
            user_expanded.append(u)   # 重复加入 user
    return (
        torch.LongTensor(user_expanded).to(device),
        torch.LongTensor(pos_items).to(device),
        torch.LongTensor(neg_items).to(device)
    )

# ============= 训练循环 =============
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for _ in range(400):  # 每 epoch 训练 400 批
        users, pos, neg = sample_batch()
        user_emb, item_emb = model()
        loss = bpr_loss(user_emb, item_emb, users, pos, neg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss={total_loss/400:.4f} | LR={scheduler.get_last_lr()[0]:.6f}")

# ============= 推理阶段 =============
model.eval()
with torch.no_grad():
    user_emb, item_emb = model()
    score_matrix = torch.matmul(user_emb, item_emb.T)

# 冷启动处理（无交互的书籍也会被推荐）
results = []
for u in tqdm(range(num_users)):
    topk_items = torch.topk(score_matrix[u], TOPK).indices.tolist()
    results.append((u, topk_items[0]))

submission = pd.DataFrame({
    'user_id': user_encoder.inverse_transform([r[0] for r in results]),
    'book_id': book_encoder.inverse_transform([r[1] for r in results])
})
submission.to_csv('submission_4.csv', index=False)
print("✅ 推荐结果已保存到 submission_4.csv")
