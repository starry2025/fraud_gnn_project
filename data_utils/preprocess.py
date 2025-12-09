import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import torch
import yaml

# ---------------------- 默认 STANDARD_ACCOUNTS（请确认） ----------------------
STANDARD_ACCOUNTS = [
    "货币资金", "结算备付金", "拆出资金净额", "交易性金融资产", "衍生金融资产",
    "应收票据净额", "应收账款净额", "应收款项融资", "预付款项净额", "应收保费净额",
    "应收分保账款净额", "应收利息净额", "应收股利净额", "其他应收款净额", "买入返售金融资产净额",
    "存货净额", "合同资产", "持有待售资产", "一年内到期的非流动资产", "其他流动资产",
    "流动资产合计", "发放贷款及垫款净额", "债权投资", "可供出售金融资产净额", "其他债权投资",
    "持有至到期投资净额", "长期应收款净额", "长期股权投资净额", "其他权益工具投资", "其他非流动金融资产",
    "长期投资净额", "投资性房地产净额", "固定资产净额", "在建工程净额", "工程物资",
    "固定资产清理", "生产性生物资产净额", "油气资产净额", "使用权资产", "无形资产净额",
    "开发支出", "商誉净额", "长期待摊费用", "递延所得税资产", "代理业务资产",
    "其他非流动资产", "非流动资产合计", "资产总计", "短期借款", "向中央银行借款",
    "吸收存款及同业存放", "拆入资金", "交易性金融负债", "衍生金融负债", "应付票据",
    "应付账款", "预收款项", "合同负债", "卖出回购金融资产款", "应付手续费及佣金",
    "应付职工薪酬", "应交税费", "应付利息", "应付股利", "保险合同准备金",
    "其他应付款", "应付分保账款", "代理买卖证券款", "代理承销证券款", "持有待售负债",
    "一年内到期的非流动负债", "其他流动负债", "递延收益-流动负债", "流动负债合计", "长期借款",
    "应付债券", "租赁负债", "长期应付款", "长期应付职工薪酬", "专项应付款",
    "长期负债合计", "预计负债", "代理业务负债", "递延所得税负债", "其他非流动负债",
    "递延收益-非流动负债", "非流动负债合计", "负债合计", "实收资本(或股本)", "其他权益工具",
    "资本公积", "盈余公积", "一般风险准备", "未分配利润", "外币报表折算差额",
    "专项储备", "其他综合收益", "归属于母公司所有者权益合计", "少数股东权益", "所有者权益合计",
    "负债与所有者权益总计"
]
# ---------------------------------------------------------------------------
def load_config(config_path: str = "configs/config.yaml") -> Tuple[Dict, Dict]:
    """
    更稳健地解析配置文件并对没有 config 的情况进行默认处理：
    - 优先使用用户提供的路径（绝对或相对于当前工作目录）
    - 否则尝试把它当成相对于 project_root（脚本的上两级）来解析
    - 如果仍未找到配置文件，则自动构造一个最小配置，且把 raw_file 指向:
        <project_root>/data/raw/data.xlsx
      （适配你给出的项目结构）
    - 返回 (raw_cfg, resolved_paths) 其中 resolved_paths 含绝对 Path
    """
    p_candidate = Path(config_path)

    # 1) 如果用户提供的路径存在（绝对或相对当前工作目录），优先使用
    if p_candidate.exists():
        p = p_candidate.resolve()
        raw_cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    else:
        # 2) fallback: 看看相对于 project_root 的位置是否存在
        project_root = Path(__file__).resolve().parent.parent  # fraud_gnn_project/...
        alt = (project_root / config_path)
        if alt.exists():
            p = alt.resolve()
            raw_cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            # 3) 未找到配置文件：构造一个最小 raw_cfg 并尽量使用你给出的项目结构
            p = None
            raw_cfg = {}
            # 以 project_root 作为 base_dir
            base_dir = project_root
            # 你的 raw 文件位置（按你提供的路径）
            raw_file_guess = base_dir / "data" / "raw" / "data.xlsx"
            processed_dir_guess = base_dir / "data" / "processed"
            windows_dir_guess = processed_dir_guess / "windows"
            node_mapping_guess = processed_dir_guess / "node_mapping.json"
            resolved = {
                "config_file": None,
                "base_dir": base_dir,
                "data": {
                    "raw_file": raw_file_guess,
                    "mapping_file": None,
                    "processed_dir": processed_dir_guess,
                    "windows_dir": windows_dir_guess,
                },
                "model": {
                    "node_mapping_file": node_mapping_guess
                },
                "training": {
                    "experiments_dir": base_dir / "experiments",
                    "checkpoint_dir": base_dir / "checkpoints"
                },
                "raw_cfg": raw_cfg
            }
            # 确保目录存在
            for d in [processed_dir_guess, windows_dir_guess, resolved["training"]["experiments_dir"],
                      resolved["training"]["checkpoint_dir"]]:
                try:
                    Path(d).mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
            # 返回早期 resolved（不继续下面的解析）
            return raw_cfg, resolved

    # --- 若至此已读到 raw_cfg（即找到了 config 文件） -----------------------
    # base_dir 解析：若配置里没有，默认以 config 文件所在目录为 base_dir
    if p is not None:
        base_dir = Path(raw_cfg.get("base_dir", "."))
        if not base_dir.is_absolute():
            base_dir = (p.parent / base_dir).resolve()
    else:
        # 理论上不会到这里，因为当 p None 已提前 return；但为安全起见：
        base_dir = Path(raw_cfg.get("base_dir", ".")).resolve()

    def resolve(subpath: Optional[str]) -> Optional[Path]:
        if subpath is None:
            return None
        q = Path(subpath)
        if q.is_absolute():
            return q
        return (base_dir / q).resolve()

    resolved = {
        "config_file": p,
        "base_dir": base_dir,
        "data": {
            "raw_file": resolve(raw_cfg.get("data", {}).get("raw_file")) or (base_dir / "data" / "raw" / "data.xlsx"),
            "mapping_file": resolve(raw_cfg.get("data", {}).get("mapping_file")),
            "processed_dir": resolve(raw_cfg.get("data", {}).get("processed_dir")) or (base_dir / "data" / "processed"),
            "windows_dir": resolve(raw_cfg.get("data", {}).get("windows_dir")) or (base_dir / "data" / "processed" / "windows"),
        },
        "model": {
            "node_mapping_file": resolve(raw_cfg.get("model", {}).get("node_mapping_file"))
                                or (base_dir / "data" / "processed" / "node_mapping.json")
        },
        "training": {
            "experiments_dir": resolve(raw_cfg.get("training", {}).get("experiments_dir")) or (base_dir / "experiments"),
            "checkpoint_dir": resolve(raw_cfg.get("training", {}).get("checkpoint_dir")) or (base_dir / "checkpoints")
        },
        "raw_cfg": raw_cfg
    }

    # 创建必要目录（如果配置里提供了）
    for d in [resolved["data"]["processed_dir"], resolved["data"]["windows_dir"],
              resolved["training"]["experiments_dir"], resolved["training"]["checkpoint_dir"]]:
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)

    return raw_cfg, resolved

def _clean_col_name(s: str) -> str:
    s = str(s)
    s = s.replace("\n", "").replace("\r", "").replace("\xa0", " ")
    s = s.strip()
    return s


def load_raw_xls(path: Path) -> pd.DataFrame:
    """
    更健壮的读取函数：
    - 会清洗列名
    - 自动识别宽表（每列为一个科目）或长表（有 account_name 列）
    - 返回长表形式 DataFrame: columns = [company_id, period, account_name, account_value, ...]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path}")

    df = pd.read_excel(path, dtype=str, engine="openpyxl")
    # 清洗列名
    df.columns = [_clean_col_name(c) for c in df.columns]
    print("DEBUG: raw columns =", list(df.columns)[:50])

    # 候选 company / period 列
    company_candidates = ["公司代码", "company_id", "company", "企业编码", "企业代码"]
    period_candidates = ["统计截止日期", "period", "date", "报告期", "report_date"]

    def find_col(candidates):
        for c in candidates:
            if c in df.columns:
                return c
        cols_lower = {col.lower(): col for col in df.columns}
        for c in candidates:
            if c.lower() in cols_lower:
                return cols_lower[c.lower()]
        return None

    company_col = find_col(company_candidates)
    period_col = find_col(period_candidates)

    if company_col is None or period_col is None:
        raise ValueError(f"无法识别 company/period 列，请确认表头。当前前 50 列：{list(df.columns)[:50]}")

    # 检查是否存在长表的 account 列
    possible_account_cols = ["表项名称", "项目名称", "科目名称", "account_name", "项目", "名称"]
    account_col = None
    for c in possible_account_cols:
        if c in df.columns:
            account_col = c
            break

    if account_col is not None:
        # 长表模式：找到一个数值列作为 amount
        non_amount = {company_col, period_col, account_col}
        amount_col = None
        for c in df.columns:
            if c in non_amount:
                continue
            try:
                s = pd.to_numeric(df[c].dropna().iloc[:50], errors="coerce")
                if s.notna().sum() > 0:
                    amount_col = c
                    break
            except Exception:
                continue
        if amount_col is None:
            raise ValueError("长表模式：未找到金额列，请检查表头。")
        df = df.rename(columns={company_col: "company_id", period_col: "period",
                                account_col: "account_name", amount_col: "account_value"})
    else:
        # 宽表模式：把除 company/period/弱报表 外的列全部 melt
        id_vars = [company_col, period_col]
        if "弱报表" in df.columns:
            id_vars.append("弱报表")
        value_vars = [c for c in df.columns if c not in id_vars]
        if len(value_vars) == 0:
            raise ValueError("宽表模式但未找到科目列（value_vars 为空）。请检查表头。")
        df = df.melt(id_vars=id_vars, value_vars=value_vars,
                     var_name="account_name", value_name="account_value")
        df = df.rename(columns={company_col: "company_id", period_col: "period"})

    # 类型转换与清洗
    df["period"] = pd.to_datetime(df["period"], errors="coerce")
    if df["period"].isna().any():
        nbad = int(df["period"].isna().sum())
        print(f"Warning: {nbad} rows have unparsable period and will be dropped.")
        df = df.dropna(subset=["period"])

    df["company_id"] = df["company_id"].astype(str)
    df["account_name"] = df["account_name"].astype(str).apply(lambda x: _clean_col_name(x))
    df["account_value"] = pd.to_numeric(df["account_value"], errors="coerce")

    return df


def load_account_mapping(mapping_path: Optional[Path]) -> Dict[str, str]:
    if mapping_path is None:
        print("Mapping path is None -> using identity mapping.")
        return {}
    mapping_path = Path(mapping_path)
    if not mapping_path.exists():
        print(f"Mapping file {mapping_path} not found. Using identity mapping.")
        return {}
    mp = pd.read_csv(mapping_path, dtype=str)
    cols = set(mp.columns)
    if not {"raw_name", "standard_name"}.issubset(cols):
        print(f"Mapping CSV 必须包含 raw_name, standard_name 两列。当前列为: {list(mp.columns)}. 使用 identity mapping。")
        return {}
    return dict(zip(mp["raw_name"].astype(str), mp["standard_name"].astype(str)))


def map_accounts(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    if mapping:
        df["account_std"] = df["account_name"].map(mapping).fillna(df["account_name"])
    else:
        df["account_std"] = df["account_name"]
    return df


def pivot_to_wide(df: pd.DataFrame, accounts: List[str]) -> pd.DataFrame:
    df_p = df.pivot_table(index=["company_id", "period"], columns="account_std", values="account_value", aggfunc="sum")
    for acc in accounts:
        if acc not in df_p.columns:
            df_p[acc] = np.nan
    df_p = df_p.reset_index()
    ordered_cols = ["company_id", "period"] + accounts
    df_p = df_p.reindex(columns=ordered_cols)
    df_p = df_p.sort_values(["company_id", "period"]).reset_index(drop=True)
    return df_p


def compute_derived_features_wide(df_wide: pd.DataFrame) -> pd.DataFrame:
    df = df_wide.copy()
    accounts = [c for c in df.columns if c not in ("company_id", "period")]

    new_cols = {}

    # 1) pct_of_assets (一次性生成所有列)
    if "资产总计" in df.columns:
        assets = df["资产总计"].replace({0: np.nan})
        for acc in accounts:
            if acc == "资产总计":
                continue
            new_cols[f"{acc}_pct_of_assets"] = df[acc] / assets

    # 2) 比率类列
    if {"流动资产合计", "流动负债合计"}.issubset(df.columns):
        new_cols["current_ratio"] = df["流动资产合计"] / df["流动负债合计"].replace({0: np.nan})
    if {"货币资金", "流动负债合计"}.issubset(df.columns):
        new_cols["cash_ratio"] = df["货币资金"] / df["流动负债合计"].replace({0: np.nan})
    if {"负债合计", "资产总计"}.issubset(df.columns):
        new_cols["debt_to_asset"] = df["负债合计"] / df["资产总计"].replace({0: np.nan})

    # 3) log1p 列（一次性计算所有原始科目的 log1p）
    raw_accounts = [c for c in df.columns
                    if c not in ("company_id", "period")
                    and not c.endswith("_pct_of_assets")
                    and not c.endswith("_log1p")]
    if raw_accounts:
        log1p_vals = np.log1p(df[raw_accounts].fillna(0.0).values.astype(float))
        log1p_df = pd.DataFrame(log1p_vals, columns=[f"{c}_log1p" for c in raw_accounts], index=df.index)
        for col in log1p_df.columns:
            new_cols[col] = log1p_df[col]

    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # 4) period-over-period pct_change：按 company_id 对原始科目批量计算 pct_change
    if raw_accounts:
        pct_list = []
        for cid, g in df.groupby("company_id"):
            g_sorted = g.sort_values("period")
            pc = g_sorted[raw_accounts].pct_change(periods=1)
            pc.index = g_sorted.index
            pct_list.append(pc)
        if pct_list:
            pct_all = pd.concat(pct_list, axis=0).sort_index()
            pct_all.columns = [f"{c}_pct_change" for c in pct_all.columns]
            df = pd.concat([df, pct_all], axis=1)

    return df


def create_masks_and_impute(df: pd.DataFrame, accounts: List[str], impute_method: str = "ffill") -> Tuple[pd.DataFrame, Dict]:
    df = df.copy()
    stats = {}

    # 1) 一次性创建所有 mask 列
    mask_df = pd.DataFrame({f"{acc}_mask": df[acc].isna().astype(int) for acc in accounts}, index=df.index)
    df = pd.concat([df, mask_df], axis=1)

    # 2) impute：按 company_id 批量处理数值列
    def impute_group(g):
        g = g.sort_values("period").reset_index(drop=True)
        if impute_method == "ffill":
            g = g.ffill().bfill()
        elif impute_method == "zero":
            g = g.fillna(0.0)
        else:
            g = g.fillna(0.0)
        return g

    df = df.groupby("company_id", group_keys=False).apply(impute_group).reset_index(drop=True)

    # 3) 统计缺失率
    for acc in accounts:
        stats[acc] = float(df[f"{acc}_mask"].mean())

    return df, stats


def fit_and_save_scalers(df: pd.DataFrame, numeric_cols: List[str], scaler_dir: Path) -> Dict[str, str]:
    scaler_paths = {}
    log1p_cols = [c for c in numeric_cols if c.endswith("_log1p")]
    if log1p_cols:
        scaler = StandardScaler()
        scaler.fit(df[log1p_cols].fillna(0.0))
        p = scaler_dir.joinpath("log1p_std.pkl")
        joblib.dump(scaler, p)
        scaler_paths["log1p_std"] = str(p)
    ratio_cols = [c for c in numeric_cols if "pct_of_assets" in c or c in ("current_ratio", "cash_ratio", "debt_to_asset")]
    if ratio_cols:
        mms = MinMaxScaler()
        mms.fit(df[ratio_cols].fillna(0.0))
        p2 = scaler_dir.joinpath("ratio_minmax.pkl")
        joblib.dump(mms, p2)
        scaler_paths["ratio_minmax"] = str(p2)
    return scaler_paths


def transform_with_saved_scalers(df: pd.DataFrame, scaler_paths: Dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    if "log1p_std" in scaler_paths:
        scaler = joblib.load(scaler_paths["log1p_std"])
        cols = [c for c in df.columns if c.endswith("_log1p")]
        if cols:
            df[cols] = scaler.transform(df[cols].fillna(0.0))
    if "ratio_minmax" in scaler_paths:
        scaler = joblib.load(scaler_paths["ratio_minmax"])
        cols = [c for c in df.columns if "pct_of_assets" in c or c in ("current_ratio", "cash_ratio", "debt_to_asset")]
        if cols:
            df[cols] = scaler.transform(df[cols].fillna(0.0))
    return df


def generate_sync_asyn_windows(df_wide: pd.DataFrame, accounts: List[str],
                               w: int, w1: int, out_dir: Path):
    """
    生成滑窗，并在每个样本中增加公司级特征 company_feats：
    - 目前固定为 3 维：[current_ratio, cash_ratio, debt_to_asset]
      若某列缺失或该行为 NaN，则用 0.0 填充。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    accounts = list(accounts)

    # 约定的公司级特征列名顺序（与模型 cfg['model']['company_feat_dim']=3 对应）
    company_feat_cols = ["current_ratio", "cash_ratio", "debt_to_asset"]

    grouped = df_wide.groupby("company_id")
    for cid, g in grouped:
        g_sorted = g.sort_values("period").reset_index(drop=True)
        periods = list(g_sorted["period"])
        T = len(periods)
        if T == 0:
            continue
        # arr shape (N_nodes, T) 仅针对节点科目
        arr = np.stack([g_sorted[acc].values.astype(float) for acc in accounts], axis=0)  # (N_nodes, T)
        for t_idx in range(T):
            min_required_idx = (w - 1) + w1 * w
            if t_idx < min_required_idx:
                continue
            sync_start = t_idx - w + 1
            sync_idx = list(range(sync_start, t_idx + 1))
            sync_vals = arr[:, sync_idx]  # (N_nodes, w)

            # 历史异步块
            asyn_blocks = []
            for m in range(1, w1 + 1):
                block_start = sync_start - m * w
                block_end = sync_start - (m - 1) * w - 1
                idxs = list(range(block_start, block_end + 1))
                block = arr[:, idxs]  # (N_nodes, w)
                asyn_blocks.append(block)
            asyn_stack = np.stack(asyn_blocks, axis=1)  # (N_nodes, w1, w)

            sync_mask = ~np.isnan(sync_vals)
            asyn_mask = ~np.isnan(asyn_stack)
            sync_vals_filled = np.nan_to_num(sync_vals, nan=0.0)
            asyn_vals_filled = np.nan_to_num(asyn_stack, nan=0.0)

            period_dt = periods[t_idx]
            period_str = pd.to_datetime(period_dt).strftime("%Y%m%d")

            # ---- 新增：公司级特征（3 维，比率）----
            feat_vals: List[float] = []
            for col in company_feat_cols:
                if col in g_sorted.columns:
                    v = g_sorted.loc[t_idx, col]
                else:
                    v = 0.0
                if pd.isna(v):
                    v = 0.0
                feat_vals.append(float(v))
            company_feats = torch.tensor(feat_vals, dtype=torch.float32)

            out = {
                "company_id": cid,
                "period": period_dt.isoformat(),
                "sync_values": torch.tensor(sync_vals_filled, dtype=torch.float32),
                "sync_mask": torch.tensor(sync_mask.astype(float), dtype=torch.float32),
                "asyn_values": torch.tensor(asyn_vals_filled, dtype=torch.float32),
                "asyn_mask": torch.tensor(asyn_mask.astype(float), dtype=torch.float32),
                "accounts": accounts,
                # 新增保存公司级比率特征
                "company_feats": company_feats,
                "company_feat_names": company_feat_cols,
            }
            out_path = out_dir.joinpath(f"{cid}_{period_str}.pt")
            torch.save(out, out_path)


def gen_mapping_template(raw_file: Path, out_path: Path):
    """读取 raw file（仅表头清洗），把所有科目列列为 raw_name，生成模板 CSV"""
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_file}")
    df = pd.read_excel(raw_file, nrows=2, dtype=str, engine="openpyxl")
    df.columns = [_clean_col_name(c) for c in df.columns]
    company_candidates = ["公司代码", "company_id", "company", "企业编码", "企业代码"]
    period_candidates = ["统计截止日期", "period", "date", "报告期", "report_date"]

    def find_col(cands):
        for c in cands:
            if c in df.columns:
                return c
        cols_lower = {col.lower(): col for col in df.columns}
        for c in cands:
            if c.lower() in cols_lower:
                return cols_lower[c.lower()]
        return None

    company_col = find_col(company_candidates)
    period_col = find_col(period_candidates)
    if company_col is None or period_col is None:
        raise ValueError("无法识别 company/period 列，无法生成模板，请手动指定列名。")

    value_vars = [c for c in df.columns if c not in (company_col, period_col, "弱报表")]
    tmpl = pd.DataFrame({"raw_name": sorted(value_vars), "standard_name": sorted(value_vars)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmpl.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved mapping template to: {out_path} (请编辑 standard_name 列后保存为 data/account_mapping.csv)")


def run_full_preprocess(config_path: str, w: int = 4, w1: int = 2):
    raw_cfg, paths = load_config(args.config)
    print("DEBUG: config_file resolved ->", paths["config_file"])
    print("DEBUG: base_dir ->", paths["base_dir"])
    print("DEBUG: raw_file ->", paths["data"]["raw_file"])
    print("DEBUG: processed_dir ->", paths["data"]["processed_dir"])
    print("DEBUG: windows_dir ->", paths["data"]["windows_dir"])
    raw_cfg, paths = load_config(config_path)
    RAW_FILE = paths["data"]["raw_file"]
    MAPPING_PATH = paths["data"]["mapping_file"]
    PROCESSED_DIR = paths["data"]["processed_dir"] or (paths["base_dir"] / "data" / "processed")
    WINDOW_CACHE_DIR = paths["data"]["windows_dir"] or (Path(PROCESSED_DIR) / "windows")
    SCALER_DIR = Path(PROCESSED_DIR) / "scalers"
    NODE_MAPPING_JSON = paths["model"]["node_mapping_file"] or (Path(PROCESSED_DIR) / "node_mapping.json")

    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
    Path(WINDOW_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    SCALER_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using RAW_FILE: {RAW_FILE}")
    print(f"Processed dir: {PROCESSED_DIR}")
    print(f"Window cache dir: {WINDOW_CACHE_DIR}")
    print(f"Mapping path: {MAPPING_PATH}")

    print("Loading raw data...")
    df_raw = load_raw_xls(RAW_FILE)
    print(f"Loaded rows (long form): {len(df_raw)}; unique accounts: {df_raw['account_name'].nunique()}")

    print("Loading mapping...")
    mapping = load_account_mapping(Path(MAPPING_PATH) if MAPPING_PATH else None)
    df_raw = map_accounts(df_raw, mapping)
    unmapped = set(df_raw["account_std"].unique()) - set(STANDARD_ACCOUNTS)
    if unmapped:
        print(f"注意: {len(unmapped)} 个映射后科目不在 STANDARD_ACCOUNTS。示例项: {list(unmapped)[:20]}")

    print("Pivoting to wide...")
    df_wide = pivot_to_wide(df_raw, STANDARD_ACCOUNTS)
    pivot_path = Path(PROCESSED_DIR) / "pivoted_accounts.parquet"
    df_wide.to_parquet(pivot_path, index=False)
    print(f"Saved pivoted to {pivot_path} rows={len(df_wide)}")

    print("Computing derived features...")
    df_derived = compute_derived_features_wide(df_wide)
    derived_path = Path(PROCESSED_DIR) / "derived_accounts.parquet"
    df_derived.to_parquet(derived_path, index=False)
    print(f"Saved derived features to {derived_path}")

    print("Creating masks and imputing...")
    df_imputed, stats = create_masks_and_impute(df_derived, STANDARD_ACCOUNTS, impute_method="ffill")
    with open(Path(PROCESSED_DIR) / "missing_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    imputed_path = Path(PROCESSED_DIR) / "imputed_accounts.parquet"
    df_imputed.to_parquet(imputed_path, index=False)
    print(f"Saved imputed to {imputed_path}")

    print("Fitting scalers...")
    numeric_cols = [c for c in df_imputed.columns if c not in ("company_id", "period")]
    scaler_paths = fit_and_save_scalers(df_imputed, numeric_cols, SCALER_DIR)
    with open(Path(PROCESSED_DIR) / "scaler_paths.json", "w", encoding="utf-8") as f:
        json.dump(scaler_paths, f, ensure_ascii=False, indent=2)
    print(f"Saved scalers: {scaler_paths}")

    print("Transforming with saved scalers...")
    df_scaled = transform_with_saved_scalers(df_imputed, scaler_paths)
    final_path = Path(PROCESSED_DIR) / "processed_final.parquet"
    df_scaled.to_parquet(final_path, index=False)
    print(f"Saved final processed to {final_path}")

    node_map = {"accounts": STANDARD_ACCOUNTS}
    with open(NODE_MAPPING_JSON, "w", encoding="utf-8") as f:
        json.dump(node_map, f, ensure_ascii=False, indent=2)
    print(f"Saved node mapping to {NODE_MAPPING_JSON}")

    print("Generating sync/asyn windows ...")
    generate_sync_asyn_windows(df_scaled, STANDARD_ACCOUNTS, w=w, w1=w1, out_dir=Path(WINDOW_CACHE_DIR))
    print(f"Generated windows saved to {WINDOW_CACHE_DIR}")


# ---------------------- CLI 支持 --------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="配置文件路径（相对或绝对）")
    parser.add_argument("--w", type=int, default=4, help="sync window length")
    parser.add_argument("--w1", type=int, default=2, help="asyn intervals")
    parser.add_argument("--gen-mapping", action="store_true", help="只生成 account_mapping_template.csv 然后退出")
    args = parser.parse_args()

    try:
        raw_cfg, resolved = load_config(args.config)
    except Exception as e:
        print(f"Error loading config: {e}")
        raise

    if args.gen_mapping:
        raw_file = resolved["data"]["raw_file"]
        if raw_file is None:
            raise SystemExit("configs 中未指定 data.raw_file，无法生成 mapping 模板。")
        out = Path(resolved["base_dir"]) / "data" / "account_mapping_template.csv"
        gen_mapping_template(raw_file, out)
        raise SystemExit(0)

    run_full_preprocess(args.config, w=args.w, w1=args.w1)