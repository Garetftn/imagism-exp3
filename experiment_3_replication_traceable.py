import re, json
import pandas as pd
import numpy as np

from functions_traceable import generate_clip_embeddings, get_dict_scores
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def clean_line(line):
    """把一行诗里的任意连续空白归一为单个空格，并去掉首尾空白"""
    return re.sub(r'\s+', ' ', line).strip()

def is_valid(line):
    """判断一行诗句应不应该被保留"""
    if not re.search(r'[A-Za-z]', line):    # 空串、纯数字、纯标点
        return False
    return True


def load_poetry(path, group, line_sep):    # group: 即诗歌的分组 imagist, modern_love
    """读取并清洗 JSON，每个有效诗行生成一条记录。line_no 从零开始。"""

    with open(path, encoding='utf-8') as f:
        data = json.load(f)      #把文件解析成字典：{诗人: [{title, poem}, ...]}。

    rows = []
    poem_id = 0
    for poet, works in data.items():
        for w in works:     #w 是列表中的一个元素，也就是一首诗的字典，如 {"title": "THE POOL", "poem": "..."}
            lines = [clean_line(line) for line in w['poem'].split(line_sep)]
            lines = [line for line in lines if is_valid(line)]
            for i, line in enumerate(lines):
                rows.append(dict(group=group, poet=poet, title=w['title'],
                poem_id=poem_id, line_no=i, text=line))
            poem_id += 1
    return pd.DataFrame(rows)

#df_all.to_csv(f'data/cleaned_{basis}_preview.csv', index=False, encoding='utf-8-sig')

"""为每一行诗产生 CLIP 向量，并计算 L2 范数、熵、方差和稀疏度等指标。
我把这些指标都加到 df_all 里了，最后保存为 CSV。"""
def add_clip_metrics(
    df,
    model_name="openai/clip-vit-base-patch32"
):
    out = df.copy()
    texts = out["text"].tolist()

    # 每个诗行对应一个向量，顺序与 texts 一致
    embeddings = generate_clip_embeddings(
        texts,
        model_name=model_name
    )

    abs_embeddings = np.abs(embeddings)
    # 每个向量的 L1 和 L2 范数
    l1_norms = abs_embeddings.sum(axis=1)
    l2_norms = np.linalg.norm(embeddings, axis=1)

    # 论文方法：p_i = |x_i| / Σ|x_j|
    probabilities = abs_embeddings / l1_norms[:, None]

    out["norm"] = l2_norms

    out["entropy"] = -np.sum(
        probabilities * np.log(probabilities + 1e-9),
        axis=1
    )

    out["variance"] = np.var(embeddings, axis=1)

    out["sparsity"] = (
        l1_norms
        / (np.sqrt(embeddings.shape[1]) * l2_norms)
    )

    return out, embeddings

"""为每一行诗计算字典指标：imag、visual、concrete。"""
def add_dictionary_metrics(
    df,
    mrc_path="resources/mrc_psychol_dict.json",
    visual_path="resources/sensorimotor_norms_dict.json",
    concrete_path="resources/concreteness_brysbaert.json"
):
    out = df.copy()
    texts = out["text"].tolist()

    dictionaries = {
        "imag": (mrc_path, "imag"),
        "visual": (visual_path, "Visual.mean"),
        "concrete": (concrete_path, "Conc.M"),
    }

    detail_frames = []
    for name, (path, score_key) in dictionaries.items():
        totals, averages, details = get_dict_scores(
            texts,
            path,
            score_key,
            token_attr="lemma_",
            normalize_by_tokens=False,
            return_details=True
        )

        out[name] = totals
        out[f"{name}_norm"] = averages

        # 明细仅包含排除标点和空白后的 token，与查词使用同一批 token。
        detail = pd.DataFrame(details)
        detail["dictionary"] = name
        detail["score_key"] = score_key
        grouped = detail.groupby("line_index")
        matched = grouped["matched"].sum()
        if name == "imag":
            counts = grouped.size()
            out["token_count"] = [int(counts.get(i, 0)) for i in range(len(out))]
        out[f"{name}_matched_count"] = [int(matched.get(i, 0)) for i in range(len(out))]
        out[f"{name}_coverage"] = (
            out[f"{name}_matched_count"] / out["token_count"].replace(0, np.nan)
        )

        # 用 line_index 按位置关联元数据，不依赖 DataFrame 原有索引。
        metadata = out[["line_id", "group", "poet", "title", "poem_id", "line_no", "text"]].copy()
        metadata["line_index"] = np.arange(len(out))
        detail = detail.merge(metadata, on="line_index", how="left", validate="many_to_one")
        detail_frames.append(detail)

    return out, pd.concat(detail_frames, ignore_index=True)


def analyze_coverage(df, word_scores, output_dir, low_threshold=0.20, top_n=10):
    """按词典和组别统计覆盖率。低覆盖率严格定义为 coverage < low_threshold。

    0 token 行的覆盖率为 NaN，单独报告，比例分母为 token_count > 0 的诗行数。
    每组保存三类示例，100% 并列时按行长排序，同时保留短行和长行。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = {"imag": "Imageability", "visual": "Visuality", "concrete": "Concreteness"}
    summary_rows = []
    example_frames = []
    metadata = ["line_id", "group", "poet", "title", "poem_id", "line_no", "text", "token_count"]

    for name, label in names.items():
        coverage_col = f"{name}_coverage"
        matched_col = f"{name}_matched_count"
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for group, frame in df.groupby("group", sort=False):
            valid = frame[frame["token_count"] > 0]
            n = len(valid)
            zero = valid[valid[matched_col] == 0]
            one = valid[valid[matched_col] == 1]
            low = valid[valid[coverage_col] < low_threshold]
            summary_rows.append({
                "dictionary": name, "group": group,
                "n_lines_total": len(frame), 
                "median_coverage": valid[coverage_col].median(),
                "mean_coverage": valid[coverage_col].mean(),
                "median_token_count": valid["token_count"].median(),
                "median_matched_count": valid[matched_col].median(),
                "zero_match_count": len(zero), "zero_match_ratio": len(zero) / n if n else np.nan,
                "one_match_count": len(one), "one_match_ratio": len(one) / n if n else np.nan,
                "low_threshold": low_threshold, "low_coverage_count": len(low),
                "low_coverage_ratio": len(low) / n if n else np.nan,
            })
            if n:
                ax.hist(valid[coverage_col], bins=np.linspace(0, 1, 21),
                        weights=np.full(n, 1 / n), histtype="step", linewidth=2,
                        label=f"{group} (n={n})")

            # 零匹配与最低非零覆盖率分别观察，避免低端示例全是零。
            positive = valid[valid[coverage_col] > 0]
            lowest = positive.sort_values([coverage_col, "token_count", "line_id"],
                                         ascending=[True, False, True]).head(top_n)
            # 并列的高覆盖率分别选短行、长行，保留行长带来的差异。
            highest_short = valid.sort_values([coverage_col, "token_count", "line_id"],
                                             ascending=[False, True, True]).head(top_n)
            highest_long = valid.sort_values([coverage_col, "token_count", "line_id"],
                                            ascending=[False, False, True]).head(top_n)
            selections = [("zero_match", zero), ("lowest_nonzero", lowest),
                          ("highest_short_first", highest_short), ("highest_long_first", highest_long)]
            for category, selected in selections:
                example = selected[metadata + [matched_col, coverage_col, name, f"{name}_norm"]].copy()
                example = example.rename(columns={matched_col: "matched_count", coverage_col: "coverage",
                                                  name: "total_score", f"{name}_norm": "average_score"})
                example["dictionary"] = name
                example["category"] = category
                example_frames.append(example)

        ax.set(xlim=(0, 1), xlabel="Coverage (matched tokens / tokens excluding punctuation and spaces)",
               ylabel="Proportion of lines per bin", title=f"{label} dictionary coverage")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"coverage_{name}.png", dpi=200)
        plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "coverage_summary.csv", index=False, encoding="utf-8-sig")
    examples = pd.concat(example_frames, ignore_index=True)
    # 逐个示例列出每次匹配及评分，重复词保留重复记录。
    matched_tokens = word_scores[word_scores["matched"]]
    token_lists = {}
    for key, frame in matched_tokens.groupby(["line_id", "dictionary"], sort=False):
        token_lists[key] = frame[["token_index", "token", "lemma", "score"]].to_dict("records")
    examples["matched_tokens_and_scores"] = [
        json.dumps(token_lists.get((row.line_id, row.dictionary), []), ensure_ascii=False)
        for row in examples.itertuples()
    ]
    examples.to_csv(output_dir / "coverage_examples.csv", index=False, encoding="utf-8-sig")
    return summary, examples


def main():
    # 与原脚本相同，从包含 data/ 与 resources/ 的项目目录运行。
    df_imag = load_poetry("data/some_imagists.json", "imagist", line_sep="*")
    df_love = load_poetry("data/modern_love_orig.json", "modern_love", line_sep="\n")
    df_all = pd.concat([df_imag, df_love], ignore_index=True)
    # group + poem_id + line_no 在本次输入版本中唯一，重复文本也保留独立编号。
    df_all["line_id"] = (
        df_all["group"] + ":" + df_all["poem_id"].astype(str)
        + ":" + df_all["line_no"].astype(str)
    )
    df_all["embedding_row"] = np.arange(len(df_all))
    output_dir = Path("data/coverage_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    #df_all, embeddings = add_clip_metrics(df_all)
    # 先保存 CLIP 结果，后面的词典步骤若失败，向量仍可检查。
    #np.save(output_dir / "poetry_line_embeddings.npy", embeddings)

    df_all, word_scores = add_dictionary_metrics(df_all)
    df_all.to_csv(output_dir / "poetry_line_metrics.csv", index=False, encoding="utf-8-sig")
    word_scores.to_csv(output_dir / "poetry_token_dictionary_scores.csv", index=False, encoding="utf-8-sig")
    analyze_coverage(df_all, word_scores, output_dir, low_threshold=0.20, top_n=10)
    print(f"已保存 {len(df_all)} 个诗行及逐 token 评分，目录为 {output_dir}")


if __name__ == "__main__":
    main()
