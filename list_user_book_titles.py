#!/usr/bin/env python3
"""
生成每个用户借书的书名列表并保存为 user_books_titles.csv
输出字段：user_id, book_ids (用 | 分隔), book_titles (用 | 分隔)

用法: 直接在工作目录运行（脚本假定 CSV 文件在当前目录）：
    python list_user_book_titles.py
"""
import pandas as pd
import os

INPUT_INTER = 'inter_preliminary.csv'
INPUT_ITEM = 'item.csv'
OUTPUT = 'user_books_titles.csv'

# 读取为字符串以避免类型不匹配
inter = pd.read_csv(INPUT_INTER, dtype=str)
book = pd.read_csv(INPUT_ITEM, dtype=str)

# 确保必要列存在
if 'user_id' not in inter.columns or 'book_id' not in inter.columns:
    raise SystemExit(f"{INPUT_INTER} 必须包含 'user_id' 和 'book_id' 列")
if 'book_id' not in book.columns or '题名' not in book.columns:
    raise SystemExit(f"{INPUT_ITEM} 必须包含 'book_id' 和 '题名' 列")

# 合并以获得书名
merged = inter.merge(book[['book_id', '题名']], on='book_id', how='left')

# 保持出现顺序且去重的帮助函数
def unique_preserve(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

# 按用户聚合
grp = merged.groupby('user_id').agg({'book_id': list, '题名': list}).reset_index()

# 转换为以 | 分隔的字符串（去重并保留出现顺序）
grp['book_ids'] = grp['book_id'].apply(lambda lst: '|'.join(unique_preserve(lst)))
grp['book_titles'] = grp['题名'].apply(lambda lst: '|'.join(unique_preserve(lst)))

out = grp[['user_id', 'book_ids', 'book_titles']]
out.to_csv(OUTPUT, index=False)

print(f"生成完成：{OUTPUT}，共 {len(out)} 个用户")
print("前 5 行样例：")
print(out.head(5).to_string(index=False))
