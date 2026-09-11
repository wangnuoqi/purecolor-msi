import json
import os

# 1. 定义路径
#file_path = "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/vis/p80_size3_area_holdout_eval/holdout_predictions.json"
file_path = "/mnt/d/nuoqi/Pure-Color/RGB-MSI-Feature/combo_stage_pipeline/vis/p70_size3_area_holdout_eval/holdout_predictions.json"

# 只要脚本运行了，这一行必定会打印出来
print(f"正在准备读取文件：{file_path}")

# 2. 检查文件是否存在
if not os.path.exists(file_path):
    print("❌ 错误：文件不存在！请确认路径是否完全正确。")
else:
    # 3. 读取数据
    print("✅ 找到文件，正在解析数据...")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"✅ 成功加载了 {len(data)} 条数据，开始统计...")

    # 4. 初始化统计变量
    pure_2_votes = 0
    pure_1_vote = 0
    mix_2_votes = 0
    mix_1_vote = 0

    # 5. 遍历统计
    for row in data:
        dataset = row.get("dataset")
        pure_votes = row.get("pure_votes", 0)
        mix_votes = row.get("mix_votes", 0)

        if dataset == "pure":
            if pure_votes == 2:
                pure_2_votes += 1
            elif pure_votes == 1:
                pure_1_vote += 1
                
        elif dataset == "mix":
            if mix_votes == 2:
                mix_2_votes += 1
            elif mix_votes == 1:
                mix_1_vote += 1

    # 6. 打印结果
    print("\n" + "="*30)
    print("📊 统计结果如下：")
    print(f"【Pure 样本中】")
    print(f"  --> 有 2 票投给 pure 的数量: {pure_2_votes}")
    print(f"  --> 有 1 票投给 pure 的数量: {pure_1_vote}")
    print(f"【Mix  样本中】")
    print(f"  --> 有 2 票投给 mix 的数量: {mix_2_votes}")
    print(f"  --> 有 1 票投给 mix 的数量: {mix_1_vote}")
    print("="*30 + "\n")