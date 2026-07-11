"""
建模分析模块 — B 负责
====================================================
功能：
1. 综合评分与排名
2. KMeans 聚类 + 画像
3. 多维度交叉分析（省份 × 类型）
4. 重点高校分布分析（211/985/双一流）
5. 关联分析（标签×类型、重点高校×招生计划）
6. 访问量对比分析
7. 地区对比分析
8. 访问量预测
9. 高级分析：综合评分排名深化 + 高校画像与趋势预测
====================================================
"""
import os
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans


class SchoolModel:
    """高校建模分析类"""

    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.feature_dir = os.path.join(
            os.path.dirname(self.base_dir), "A_feature_engineering", "output"
        )
        self.output_dir = os.path.join(self.base_dir, "output")
        os.makedirs(self.output_dir, exist_ok=True)

        # 读取 A 输出的数据
        self.score_df = pd.read_csv(
            os.path.join(self.feature_dir, "for_scoring.csv"), encoding="utf-8-sig"
        )
        self.cluster_df = pd.read_csv(
            os.path.join(self.feature_dir, "for_clustering.csv"), encoding="utf-8-sig"
        )
        self.analysis_df = pd.read_csv(
            os.path.join(self.feature_dir, "for_analysis.csv"), encoding="utf-8-sig"
        )
        print(f"✅ 读取评分数据: {len(self.score_df)} 条")
        print(f"✅ 读取聚类数据: {len(self.cluster_df)} 条")
        print(f"✅ 读取全量数据: {len(self.analysis_df)} 条, {len(self.analysis_df.columns)} 列")

    # ── 1. 综合评分 ──────────────────────────────────────
    def calc_composite_score(self) -> pd.DataFrame:
        """加权综合评分 + 排名"""
        df = self.score_df.copy()
        weights = {"f985": 0.30, "f211": 0.25, "dual_class": 0.20,
                   "level_score": 0.15, "type_score": 0.07, "admissions": 0.03}
        df["composite_score"] = 0.0
        for col, w in weights.items():
            if col in df.columns:
                df["composite_score"] += df[col] * w
        df["composite_score"] = (df["composite_score"] * 100).round(2)
        df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        self.score_df = df
        print(f"✅ 综合评分完成，分数范围 [{df['composite_score'].min():.1f}–{df['composite_score'].max():.1f}]")
        return df

    # ── 2. KMeans 聚类 ──────────────────────────────────
    def kmeans_cluster(self, n_clusters: int = 4) -> tuple:
        """KMeans 聚类，返回聚类标签和中心"""
        cols = ["f211", "f985", "dual_class", "level_score", "admissions", "type_score"]
        use = [c for c in cols if c in self.cluster_df.columns]
        X = self.cluster_df[use].values

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_df["cluster"] = kmeans.fit_predict(X)

        centers = pd.DataFrame(kmeans.cluster_centers_, columns=use)
        centers["cluster"] = list(range(n_clusters))
        # 按第一个特征排序使聚类有序
        centers = centers.sort_values(use[0], ascending=False).reset_index(drop=True)
        # 重新映射 cluster id
        id_map = dict(zip(centers["cluster"], range(n_clusters)))
        self.cluster_df["cluster"] = self.cluster_df["cluster"].map(id_map)
        centers["cluster"] = list(range(n_clusters))

        print(f"✅ KMeans {n_clusters} 类聚类完成")
        return self.cluster_df, centers

    def merge_cluster_info(self) -> pd.DataFrame:
        """聚类标签合并到评分结果"""
        self.score_df = self.score_df.merge(
            self.cluster_df[["school_id", "cluster"]], on="school_id", how="left"
        )
        return self.score_df

    # ── 3. 交叉分析（省份 × 类型/层次） ─────────────────
    def cross_province_type(self) -> dict:
        """省份 × 院校类型 / 办学类型 / 学历层次 交叉表"""
        df = self.analysis_df.copy()
        results = {}

        for row_col, col_name in [
            ("province_name", "type_name"),
            ("province_name", "nature_name"),
            ("province_name", "level_name"),
        ]:
            if row_col in df.columns and col_name in df.columns:
                ct = pd.crosstab(df[row_col], df[col_name])
                path = os.path.join(self.output_dir, f"cross_{row_col}_{col_name}.csv")
                ct.to_csv(path, encoding="utf-8-sig")
                results[f"{row_col}_{col_name}"] = ct
                print(f"✅ 交叉表: {row_col} × {col_name} ({ct.shape})")

        return results

    # ── 4. 重点高校分布 ────────────────────────────────
    def key_school_distribution(self) -> pd.DataFrame:
        """各省 211/985/双一流 数量及占比"""
        df = self.analysis_df.copy()
        if "province_name" not in df.columns:
            return pd.DataFrame()

        prov = df.groupby("province_name").agg(
            school_cnt=("school_id", "count"),
            cnt_211=("f211", "sum"),
            cnt_985=("f985", "sum"),
            cnt_dual=("dual_class", "sum"),
            cnt_admissions=("admissions", "sum"),
        ).reset_index()

        prov["211占比"] = (prov["cnt_211"] / prov["school_cnt"] * 100).round(2)
        prov["985占比"] = (prov["cnt_985"] / prov["school_cnt"] * 100).round(2)
        prov["双一流占比"] = (prov["cnt_dual"] / prov["school_cnt"] * 100).round(2)
        prov = prov.sort_values("school_cnt", ascending=False).reset_index(drop=True)

        path = os.path.join(self.output_dir, "key_school_distribution.csv")
        prov.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 重点高校分布导出: {path}")
        return prov

    # ── 5. 关联分析 ────────────────────────────────────
    def correlation_analysis(self) -> dict:
        """标签×类型关联 / 重点高校×招生计划关联"""
        df = self.analysis_df.copy()
        results = {}

        # 5a. 标签 × 院校类型
        if "tag_name" in df.columns and "type_name" in df.columns:
            tag_type = pd.crosstab(df["tag_name"], df["type_name"])
            path = os.path.join(self.output_dir, "corr_tag_type.csv")
            tag_type.to_csv(path, encoding="utf-8-sig")
            results["tag_type"] = tag_type

        # 5b. 211/985/双一流 × 强基计划
        key_cols = ["f211", "f985", "dual_class"]
        for col in key_cols:
            if col in df.columns and "admissions" in df.columns:
                ct = pd.crosstab(df[col], df["admissions"],
                                 margins=True, margins_name="合计")
                path = os.path.join(self.output_dir, f"corr_{col}_admissions.csv")
                ct.to_csv(path, encoding="utf-8-sig")
                results[f"{col}_admissions"] = ct

        # 5c. 平均访问量 × 类型
        if "type_name" in df.columns and "view_total_num" in df.columns:
            view_type = df.groupby("type_name")["view_total_num"].agg(["mean", "median", "count"]).round(0)
            view_type.columns = ["平均访问量", "中位数访问量", "学校数"]
            view_type = view_type.sort_values("平均访问量", ascending=False)
            path = os.path.join(self.output_dir, "corr_view_type.csv")
            view_type.to_csv(path, encoding="utf-8-sig")
            results["view_type"] = view_type

        print(f"✅ 关联分析完成，生成 {len(results)} 个结果")
        return results

    # ── 6. 访问量分析 ──────────────────────────────────
    def visit_analysis(self) -> dict:
        """访问量多维度分析"""
        df = self.analysis_df.copy()
        results = {}

        if "view_total_num" not in df.columns:
            return results

        # 6a. Top 20 访问量学校
        top20 = df.nlargest(20, "view_total_num")[
            ["school_id", "name", "province_name", "view_total_num", "view_month", "view_week"]
        ].copy()
        top20["view_total_num"] = top20["view_total_num"].round(0).astype(int)
        path = os.path.join(self.output_dir, "visit_top20.csv")
        top20.to_csv(path, index=False, encoding="utf-8-sig")
        results["top20"] = top20

        # 6b. 按省份平均访问量
        if "province_name" in df.columns:
            prov_view = df.groupby("province_name")["view_total_num"].agg(["mean", "sum", "count"])
            prov_view.columns = ["平均访问量", "总访问量", "学校数"]
            prov_view = prov_view.sort_values("平均访问量", ascending=False).reset_index()
            path = os.path.join(self.output_dir, "visit_by_province.csv")
            prov_view.to_csv(path, index=False, encoding="utf-8-sig")
            results["by_province"] = prov_view

        # 6c. 按办学类型平均访问量
        if "nature_name" in df.columns:
            nat_view = df.groupby("nature_name")["view_total_num"].agg(["mean", "count"])
            nat_view.columns = ["平均访问量", "学校数"]
            nat_view = nat_view.sort_values("平均访问量", ascending=False).reset_index()
            path = os.path.join(self.output_dir, "visit_by_nature.csv")
            nat_view.to_csv(path, index=False, encoding="utf-8-sig")
            results["by_nature"] = nat_view

        # 6d. 按学历层次平均访问量
        if "level_name" in df.columns:
            lv_view = df.groupby("level_name")["view_total_num"].agg(["mean", "count"])
            lv_view.columns = ["平均访问量", "学校数"]
            lv_view = lv_view.sort_values("平均访问量", ascending=False).reset_index()
            path = os.path.join(self.output_dir, "visit_by_level.csv")
            lv_view.to_csv(path, index=False, encoding="utf-8-sig")
            results["by_level"] = lv_view

        # 6e. 211/985 学校 vs 普通学校 访问量对比
        if "f211" in df.columns:
            comp = df.groupby("f211")["view_total_num"].agg(["mean", "median", "count"])
            comp.index = ["非211", "211"]
            comp.columns = ["平均访问量", "中位数", "学校数"]
            path = os.path.join(self.output_dir, "visit_211_comparison.csv")
            comp.to_csv(path, encoding="utf-8-sig")
            results["211_comparison"] = comp

        print(f"✅ 访问量分析完成，生成 {len(results)} 个结果")
        return results

    # ── 7. 地区对比分析 ────────────────────────────────
    def regional_comparison(self) -> pd.DataFrame:
        """各省份高校质量对比"""
        df = self.analysis_df.copy()
        if "province_name" not in df.columns:
            return pd.DataFrame()

        prov = df.groupby("province_name").agg(
            school_cnt=("school_id", "count"),
            cnt_211=("f211", "sum"),
            cnt_985=("f985", "sum"),
            cnt_dual=("dual_class", "sum"),
            cnt_admissions=("admissions", "sum"),
            avg_view=("view_total_num", "mean"),
        ).reset_index()

        prov["211占比"] = (prov["cnt_211"] / prov["school_cnt"] * 100).round(1)
        prov["985占比"] = (prov["cnt_985"] / prov["school_cnt"] * 100).round(1)
        prov["双一流占比"] = (prov["cnt_dual"] / prov["school_cnt"] * 100).round(1)
        prov["平均访问量"] = prov["avg_view"].round(0).astype(int)

        # 综合质量得分（归一化后加权）
        scaler_cols = ["211占比", "985占比", "双一流占比"]
        for c in scaler_cols:
            mn, mx = prov[c].min(), prov[c].max()
            if mx > mn:
                prov[f"{c}_norm"] = ((prov[c] - mn) / (mx - mn)).round(3)
            else:
                prov[f"{c}_norm"] = 0.5
        prov["质量综合分"] = (
            prov.get("211占比_norm", 0) * 0.4
            + prov.get("985占比_norm", 0) * 0.4
            + prov.get("双一流占比_norm", 0) * 0.2
        ).round(3)
        prov = prov.sort_values("质量综合分", ascending=False).reset_index(drop=True)

        path = os.path.join(self.output_dir, "regional_comparison.csv")
        prov.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 地区对比分析导出: {path}")
        return prov

    # ── 8. 访问量预测（简单回归预测） ─────────────────
    def predict_visits(self) -> pd.DataFrame:
        """
        基于 view_month 和 view_week 预测未来访问量。
        使用简单线性趋势：假设月访问量 = view_month, 周访问量 = view_week,
        预测下月 = view_month * (1 + 周增长率)
        """
        df = self.analysis_df.copy()
        if "view_month" not in df.columns or "view_week" not in df.columns:
            return pd.DataFrame()

        pred = df[["school_id", "name", "province_name",
                    "view_total_num", "view_month", "view_week"]].copy()

        # 周增长率（周访问量 / 月访问量 * 4.3 归一化）
        pred["周增长率"] = pred.apply(
            lambda r: (r["view_week"] / r["view_month"])
            if r["view_month"] > 0 and r["view_week"] > 0
            else 0.0,
            axis=1,
        ).round(4)

        # 预测下月访问量
        pred["预测下月访问量"] = (pred["view_month"] * (1 + pred["周增长率"])).round(0).astype(int)
        # 访问量趋势：正增长 / 持平 / 下降
        pred["趋势"] = pred["周增长率"].apply(
            lambda x: "增长" if x > 0.05 else ("下降" if x < -0.05 else "持平")
        )
        pred = pred.sort_values("预测下月访问量", ascending=False).reset_index(drop=True)

        path = os.path.join(self.output_dir, "visit_prediction.csv")
        pred.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 访问量预测导出: {path}")
        return pred

    # ── 9a. 高级分析1：评分排名深化 ──────────────────
    def advanced_scoring_analysis(self) -> dict:
        """
        深化评分排名分析：
        - 分数分布统计
        - 各类型学校平均分
        - 各省份平均分
        - 排名区间分布
        """
        results = {}
        df = self.score_df.copy()

        if "composite_score" not in df.columns:
            return results

        # 分数分布分段
        bins = [0, 20, 40, 60, 80, 90, 95, 100]
        labels = ["0-20", "20-40", "40-60", "60-80", "80-90", "90-95", "95-100"]
        df["分数段"] = pd.cut(df["composite_score"], bins=bins, labels=labels, right=True)
        score_dist = df["分数段"].value_counts().sort_index()
        score_dist_df = score_dist.reset_index()
        score_dist_df.columns = ["分数段", "学校数"]
        path = os.path.join(self.output_dir, "adv_score_distribution.csv")
        score_dist_df.to_csv(path, index=False, encoding="utf-8-sig")
        results["score_dist"] = score_dist_df

        # 各省份平均分（score_df 已有 province_name）
        if "province_name" in df.columns:
            prov_score = df.groupby("province_name")["composite_score"].agg(
                ["mean", "median", "min", "max", "count"]
            ).round(2).sort_values("mean", ascending=False).reset_index()
            path = os.path.join(self.output_dir, "adv_score_by_province.csv")
            prov_score.to_csv(path, index=False, encoding="utf-8-sig")
            results["score_by_prov"] = prov_score

        # 各院校类型平均分（从 analysis_df 取 type_name）
        if "type_name" in self.analysis_df.columns:
            type_data = self.analysis_df[["school_id", "type_name"]].drop_duplicates()
            merged = df.merge(type_data, on="school_id", how="left")
            type_score = merged.groupby("type_name")["composite_score"].agg(
                ["mean", "count"]
            ).round(2).sort_values("mean", ascending=False).reset_index()
            path = os.path.join(self.output_dir, "adv_score_by_type.csv")
            type_score.to_csv(path, index=False, encoding="utf-8-sig")
            results["score_by_type"] = type_score

        print(f"✅ 高级评分分析完成，生成 {len(results)} 个结果")
        return results

    # ── 9b. 高级分析2：高校画像与趋势预测 ────────────
    def advanced_profile_prediction(self) -> dict:
        """
        高校画像细化 + 发展趋势预测：
        - 每类聚类的详细画像（含访问量、省份分布）
        - 基于当前特征的"发展潜力"评分
        """
        results = {}
        df = self.analysis_df.copy()

        if "cluster" not in df.columns:
            # 如果聚类还没做，先合并
            if "cluster" in self.score_df.columns:
                df = df.merge(
                    self.score_df[["school_id", "cluster"]],
                    on="school_id", how="left"
                )
            else:
                return results

        # 画像：按聚类分组聚合多维度均值
        cluster_cols = [c for c in [
            "f211", "f985", "dual_class", "level_score",
            "admissions", "type_score", "view_total_num",
            "view_month", "view_week"
        ] if c in df.columns]

        profile = df.groupby("cluster")[cluster_cols].agg(["mean", "std"]).round(4)
        # 展平列名
        profile.columns = [f"{col}_{stat}" for col, stat in profile.columns]
        profile = profile.reset_index()

        # 各类学校数量
        counts = df.groupby("cluster").size().reset_index(name="学校数量")
        profile = counts.merge(profile, on="cluster", how="left")

        # 各类的 top 省份分布
        if "province_name" in df.columns:
            top_provs = []
            for cid in sorted(df["cluster"].unique()):
                sub = df[df["cluster"] == cid]
                top3 = sub["province_name"].value_counts().head(3)
                top_provs.append({
                    "cluster": cid,
                    "top省份1": top3.index[0] if len(top3) > 0 else "",
                    "top省份1数量": int(top3.values[0]) if len(top3) > 0 else 0,
                    "top省份2": top3.index[1] if len(top3) > 1 else "",
                    "top省份3": top3.index[2] if len(top3) > 2 else "",
                })
            prov_df = pd.DataFrame(top_provs)
            profile = profile.merge(prov_df, on="cluster", how="left")

        path = os.path.join(self.output_dir, "adv_cluster_detail_profile.csv")
        profile.to_csv(path, index=False, encoding="utf-8-sig")
        results["detail_profile"] = profile

        # 发展潜力评分：强特征(211/985/双一流/招生) + 访问量增长
        if "view_total_num" in df.columns and "view_month" in df.columns and "view_week" in df.columns:
            pot = df[["school_id", "name", "province_name",
                      "f211", "f985", "dual_class", "admissions",
                      "view_total_num", "view_month", "view_week"]].copy()
            pot["访问量分"] = (pot["view_total_num"] / pot["view_total_num"].max() * 30).fillna(0)
            pot["增长分"] = pot.apply(
                lambda r: min(20, (r["view_week"] / max(r["view_month"], 1)) * 100)
                if r["view_month"] > 0 else 0,
                axis=1
            )
            pot["发展潜力分"] = (
                pot["f211"] * 15 + pot["f985"] * 15 + pot["dual_class"] * 10
                + pot["admissions"] * 5 + pot["访问量分"] + pot["增长分"]
            ).round(1)
            pot = pot.sort_values("发展潜力分", ascending=False).reset_index(drop=True)
            pot["潜力排名"] = pot.index + 1
            path = os.path.join(self.output_dir, "adv_development_potential.csv")
            pot.to_csv(path, index=False, encoding="utf-8-sig")
            results["potential"] = pot
            print(f"✅ 发展潜力评分完成，范围 [{pot['发展潜力分'].min():.1f}–{pot['发展潜力分'].max():.1f}]")

        print(f"✅ 高校画像与趋势预测完成，生成 {len(results)} 个结果")
        return results

    # ── 导出汇总 ──────────────────────────────────────
    def export_all_result(self):
        """导出所有标准结果"""
        # 评分结果
        path1 = os.path.join(self.output_dir, "scoring_result.csv")
        self.score_df.to_csv(path1, index=False, encoding="utf-8-sig")

        # 聚类结果
        path2 = os.path.join(self.output_dir, "clustering_result.csv")
        self.cluster_df.to_csv(path2, index=False, encoding="utf-8-sig")

        # 聚类中心
        _, centers = self.kmeans_cluster()
        path3 = os.path.join(self.output_dir, "cluster_profile.csv")
        centers.to_csv(path3, index=False, encoding="utf-8-sig")

        # 结论文本
        conclusion = """
高校建模分析结论
========================================
1. 综合评分：985权重最高(0.3)，其次211(0.25)、双一流(0.2)、学历层次(0.15)
2. KMeans聚类：4类院校，按 211/985/双一流/层次 区分
3. 交叉分析：省份×院校类型/办学类型/学历层次 交叉表已输出
4. 重点高校分布：各省 211/985/双一流 数量及占比
5. 关联分析：标签×类型、重点高校×招生计划、访问量×类型
6. 访问量分析：Top20、按省份/类型/层次、211对比
7. 地区对比：各省高校质量综合评分
8. 访问量预测：基于月/周访问量的趋势预测
9. 高级分析1：评分分布、各省/各类型平均分
10.高级分析2：聚类详细画像、发展潜力评分
========================================
"""
        path4 = os.path.join(self.output_dir, "analysis_conclusions.txt")
        with open(path4, "w", encoding="utf-8") as f:
            f.write(conclusion.strip())
        print("✅ B 模块全部结果导出完成")

    # ── 一键运行 ──────────────────────────────────────
    def run_all(self):
        print("\n" + "=" * 50)
        print("  B - 建模分析模块开始执行")
        print("=" * 50)

        print("\n📊 1. 综合评分...")
        self.calc_composite_score()

        print("\n📊 2. KMeans 聚类...")
        self.kmeans_cluster()
        self.merge_cluster_info()

        print("\n📊 3. 交叉分析（省份×类型/层次）...")
        self.cross_province_type()

        print("\n📊 4. 重点高校分布分析...")
        self.key_school_distribution()

        print("\n📊 5. 关联分析...")
        self.correlation_analysis()

        print("\n📊 6. 访问量分析...")
        self.visit_analysis()

        print("\n📊 7. 地区对比分析...")
        self.regional_comparison()

        print("\n📊 8. 访问量预测...")
        self.predict_visits()

        print("\n📊 9. 高级分析（评分深化+画像预测）...")
        self.advanced_scoring_analysis()
        self.advanced_profile_prediction()

        print("\n📊 10. 导出全部结果...")
        self.export_all_result()

        print("\n" + "=" * 50)
        print("  ✅ B 建模分析全部完成！")
        print(f"  📁 输出目录: {self.output_dir}")
        print("=" * 50)


if __name__ == "__main__":
    model = SchoolModel()
    model.run_all()
