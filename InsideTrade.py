import argparse
import warnings
import logging
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from price_cache import fetch_stock_prices
from tqdm import tqdm
import yfinance as yf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, classification_report
)
import xgboost as xgb

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops

import math
from torch_geometric.data import HeteroData
from torch_geometric.nn import to_hetero
from torch_geometric.nn import GATv2Conv, to_hetero

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

PRICE_WINDOW_DAYS      = 20     
ABNORMAL_MOVE_THRESH   = 0.10   
CO_TRADE_WINDOW_DAYS   = 7      
YFINANCE_PERIOD        = "6y"   
RANDOM_STATE           = 42
GNN_EPOCHS             = 100
GNN_HIDDEN             = 64
GNN_LR                 = 0.005

COLUMN_ALIASES = {
    "ticker":          ["Ticker", "issuerticker", "symbol", "stockticker"],
    "insider_name":    ["InsiderName", "insidername", "name", "filer"],
    "transaction_date":["transactiondate", "filingdate", "date", "TradeDate"],
    "shares":          ["transactionshares", "shares", "Quantity", "Owned"],
    "price":           ["transactionpricepershare", "Price", "avgprice", "shareprice"],
    "value":           ["transactionvalue", "totalvalue", "dollarvalue", "Value"],
    "trade_type":      ["transactioncode", "TradeType", "buysell", "TransactionType"],
    "role":            ["role", "Title", "insiderrole"],
}


def resolve_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_lower = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.lower().replace(" ", "").replace("_", "")
            if key in col_lower:
                rename[col_lower[key]] = canonical
                break
    df = df.rename(columns=rename)
    missing = [c for c in COLUMN_ALIASES if c not in df.columns]
    if missing:
        for c in missing:
            df[c] = np.nan
    return df


def load_form4(csv_path: str) -> pd.DataFrame:
    log.info("Loading Form 4 data from %s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    df = resolve_columns(df)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df = df.dropna(subset=["ticker", "transaction_date"])
    df["ticker"] = df["ticker"].str.upper().str.strip()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").abs()
    df["price"]  = pd.to_numeric(df["price"],  errors="coerce").abs()
    df["value"]  = pd.to_numeric(df["value"],  errors="coerce").abs()

    mask = df["value"].isna() & df["shares"].notna() & df["price"].notna()
    df.loc[mask, "value"] = df.loc[mask, "shares"] * df.loc[mask, "price"]
    df["insider_name"] = df["insider_name"].fillna("UNKNOWN").str.strip().str.upper()
    df["role"]         = df["role"].fillna("UNKNOWN").str.strip().str.upper()

    if "trade_type" in df.columns:
        df["trade_type"] = df["trade_type"].astype(str).str.upper()
        df["is_purchase"] = df["trade_type"].isin(["P", "BUY", "PURCHASE", "A"]).astype(int)
    else:
        df["is_purchase"] = 0
    log.info("Loaded %d Form 4 rows for %d unique tickers", len(df), df["ticker"].nunique())
    return df.reset_index(drop=True)

def clean_csv_missing_tickers(csv_path: str, found_tickers: set[str]) -> None:
    df = pd.read_csv(csv_path, low_memory=False)
    df = resolve_columns(df)
    df["ticker"] = df["ticker"].str.upper().str.strip()

    df = df[df["ticker"].isin(found_tickers)]

    clean_path = csv_path.replace(".csv", "_cleaned.csv")
    df.to_csv(clean_path, index=False)

_spy_returns = None

def get_spy_returns() -> pd.Series:
    global _spy_returns
    if _spy_returns is None:
        spy = yf.download("SPY", period="5y", auto_adjust=True, progress=False)
        _spy_returns = spy["Close"].squeeze().pct_change()
    return _spy_returns
def compute_abnormal_return(trade_date, ticker, prices,
                            window=PRICE_WINDOW_DAYS) -> float | None:
    if ticker not in prices:
        return None
    try:
        px = prices[ticker]["close"]
        if isinstance(px, pd.DataFrame):
            px = px.squeeze()
        spy     = get_spy_returns()

        future  = px[px.index > trade_date]
        if len(future) < window:
            return None

        p0, p1  = px[px.index >= trade_date].iloc[0], future.iloc[window - 1]
        stock_r = (p1 - p0) / p0

        spy_w   = spy[(spy.index > trade_date)].iloc[:window]
        mkt_r   = (1 + spy_w).prod() - 1 if len(spy_w) >= window else 0.0

        abnormal_r = stock_r - mkt_r
        
        if isinstance(abnormal_r, pd.Series):
            return float(abnormal_r.iloc[0])
        return float(abnormal_r)
             
    except Exception:
        return None

def compute_forward_return(trade_date: pd.Timestamp,
                           ticker: str,
                           prices: dict,
                           window: int = PRICE_WINDOW_DAYS) -> float | None:
    if ticker not in prices:
        return None
    px = prices[ticker]["close"]
    try:
        future = px[px.index > trade_date]
        if len(future) < window:
            return None
        price_entry = px[px.index >= trade_date].iloc[0]
        price_exit  = future.iloc[window - 1]
        return (price_exit - price_entry) / price_entry
    except Exception:
        return None


def build_labels(df: pd.DataFrame, prices: dict) -> pd.DataFrame:
    returns = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Labels"):
        fwd = compute_abnormal_return(row["transaction_date"], row["ticker"], prices)
        returns.append(fwd)
    df["forward_return"] = returns
    # Drop rows where we couldn't compute a return (ticker missing from yfinance)
    before = len(df)
    df = df.dropna(subset=["forward_return"])
    
    df["forward_return"] = df["forward_return"].astype(float)
    
    df["suspicious"] = (df["forward_return"].abs() >= ABNORMAL_MOVE_THRESH).astype(int)
    return df.reset_index(drop=True)

def add_flat_features(df: pd.DataFrame, prices: dict) -> pd.DataFrame:
    df = df.sort_values(["insider_name", "transaction_date"])
    df["days_since_last_trade"] = df.groupby("insider_name")["transaction_date"].diff().dt.days.fillna(999)
    df["trade_freq"] = df.groupby("insider_name").cumcount() + 1

    df["dow"]   = df["transaction_date"].dt.dayofweek
    df["month"] = df["transaction_date"].dt.month

    le = LabelEncoder()
    df["role_enc"] = le.fit_transform(df["role"].astype(str))
    
    df["log_value"] = np.log1p(df["value"].fillna(0))

    df["Date Filed Open"] = pd.to_datetime(df["Date Filed Open"], errors="coerce")
    df["reporting_lag"] = (df["Date Filed Open"] - df["transaction_date"]).dt.days

    df["reporting_lag"] = df["reporting_lag"].apply(lambda x: max(x, 0) if pd.notna(x) else 0)

    df["Owned"] = pd.to_numeric(df["Owned"], errors="coerce").fillna(0)
    
    df["pct_portfolio_traded"] = df["shares"] / (df["Owned"] + df["shares"] + 1e-5)
    
    df["trade_type"] = df["trade_type"].astype(str).str.upper()
    df["is_buy"] = df["trade_type"].isin(["P", "BUY", "PURCHASE"]).astype(int)

    def vol_before(ticker, date):
        if ticker not in prices: return np.nan
        px = prices[ticker]["close"]
        hist = px[px.index < date].tail(25)
        if len(hist) < 5: return np.nan
        return hist.pct_change().std()

    df["pre_vol"] = [vol_before(r.ticker, r.transaction_date) for _, r in df.iterrows()]

    return df


FLAT_FEATURE_COLS = [
    "is_buy", "log_value", "days_since_last_trade",
    "trade_freq", "dow", "month", "role_enc", "pre_vol",
    "reporting_lag", "pct_portfolio_traded"
]

def build_graph(df: pd.DataFrame) -> tuple[HeteroData, dict]:
    data = HeteroData()

    insider_agg = df.groupby("insider_name").agg(
        mean_log_value=("log_value", "mean"),
        trade_freq=("trade_freq", "last"), 
        mean_is_purchase=("is_purchase", "mean"),
        mean_pre_vol=("pre_vol", "mean"),
        role_enc=("role_enc", lambda x: x.mode()[0]),
        label=("suspicious", "max"),
    ).fillna(0)

    insider_list = insider_agg.index.tolist()
    insider_idx = {name: i for i, name in enumerate(insider_list)}

    data['insider'].x = torch.tensor(insider_agg.iloc[:, :-1].values, dtype=torch.float)
    data['insider'].y = torch.tensor(insider_agg["label"].values, dtype=torch.long)

    company_agg = df.groupby("ticker").agg(
        total_volume_log=("log_value", "sum"),
        mean_company_vol=("pre_vol", "mean")
    ).fillna(0)

    company_list = company_agg.index.tolist()
    company_idx = {ticker: i for i, ticker in enumerate(company_list)}

    data['company'].x = torch.tensor(company_agg.values, dtype=torch.float)

    src_tc, dst_tc = [], []
    for _, row in df.iterrows():
        src_tc.append(insider_idx[row["insider_name"]])
        dst_tc.append(company_idx[row["ticker"]])

    data['insider', 'trades', 'company'].edge_index = torch.tensor([src_tc, dst_tc], dtype=torch.long)
    data['company', 'traded_by', 'insider'].edge_index = torch.tensor([dst_tc, src_tc], dtype=torch.long)

    edge_src, edge_dst, edge_weights = [], [], []
    MIN_TRADE_VALUE = 1000 

    ticker_groups = df.groupby("ticker")
    for ticker, grp in tqdm(ticker_groups, desc="Temporal Edges"):
        grp = grp.sort_values("transaction_date")

        rows = grp[["insider_name", "transaction_date", "value", "is_buy"]].values
        
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                name_i, date_i, val_i, is_buy_i = rows[i]
                name_j, date_j, val_j, is_buy_j = rows[j]
                
                gap_days = (pd.Timestamp(date_j) - pd.Timestamp(date_i)).days
                if gap_days > CO_TRADE_WINDOW_DAYS:
                    break  

                if name_i == name_j:
                    continue
                    
                if is_buy_i != is_buy_j:
                    continue

                if pd.isna(val_i) or pd.isna(val_j) or val_i < MIN_TRADE_VALUE or val_j < MIN_TRADE_VALUE:
                    continue

                idx_i = insider_idx[name_i]
                idx_j = insider_idx[name_j]

                decay_weight = math.exp(-0.5 * gap_days)

                edge_src.extend([idx_i, idx_j])
                edge_dst.extend([idx_j, idx_i])
                edge_weights.extend([decay_weight, decay_weight])

    if edge_src:
        data['insider', 'co_trades', 'insider'].edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        data['insider', 'co_trades', 'insider'].edge_attr = torch.tensor(edge_weights, dtype=torch.float).view(-1, 1)
    else:
        data['insider', 'co_trades', 'insider'].edge_index = torch.empty((2, 0), dtype=torch.long)
        data['insider', 'co_trades', 'insider'].edge_attr = torch.empty((0, 1), dtype=torch.float)
    
    return data, insider_idx

def run_xgboost(df: pd.DataFrame, feature_cols: list) -> dict:
    df = df.sort_values("transaction_date").reset_index(drop=True)
    
    feat_df = df[feature_cols + ["suspicious"]].dropna()
    X = feat_df[feature_cols].values
    y = feat_df["suspicious"].values

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    proba   = model.predict_proba(X_test)[:, 1]
    preds   = model.predict(X_test)

    results = evaluate(y_test, preds, proba, label="XGBoost")
    return results

class BaseGAT(torch.nn.Module):
    def __init__(self, hidden: int, out_channels: int, heads: int = 4):
        super().__init__()
        
        self.conv1 = GATv2Conv(
            (-1, -1), 
            hidden // heads, 
            heads=heads, 
            dropout=0.4, 
            add_self_loops=False
        )
        
        self.conv2 = GATv2Conv(
            (-1, -1), 
            hidden, 
            heads=heads, 
            concat=False, 
            dropout=0.4, 
            add_self_loops=False
        )

        self.head  = torch.nn.Linear(hidden, out_channels)
        
        self.feat_drop = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.feat_drop(x)
        
        emb = self.conv2(x, edge_index)
        emb_act = F.elu(emb)
        
        out = self.head(self.feat_drop(emb_act))
        
        return out, emb_act

def run_gnn(data: HeteroData) -> tuple[dict, np.ndarray]:
    torch.manual_seed(RANDOM_STATE)

    base_model = BaseGAT(hidden=GNN_HIDDEN, out_channels=2, heads=4)
    model = to_hetero(base_model, data.metadata(), aggr='sum')

    n_insiders = data['insider'].num_nodes
    idx   = torch.randperm(n_insiders)
    split = int(0.8 * n_insiders)
    train_mask = torch.zeros(n_insiders, dtype=torch.bool)
    test_mask  = torch.zeros(n_insiders, dtype=torch.bool)
    train_mask[idx[:split]]  = True
    test_mask [idx[split:]]  = True

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    data['insider'].x = torch.tensor(scaler.fit_transform(data['insider'].x.numpy()), dtype=torch.float)
    data['company'].x = torch.tensor(scaler.fit_transform(data['company'].x.numpy()), dtype=torch.float)

    pos = int(data['insider'].y[train_mask].sum())
    neg = int((data['insider'].y[train_mask] == 0).sum())
    weight = torch.tensor([1.0, neg / max(pos, 1)])

    optimizer = torch.optim.Adam(model.parameters(), lr=GNN_LR, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss(weight=weight)

    model.train()
    for epoch in range(1, GNN_EPOCHS + 1):
        optimizer.zero_grad()

        out_dict, _ = model(data.x_dict, data.edge_index_dict)
        
        loss = criterion(out_dict['insider'][train_mask], data['insider'].y[train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            log.info("  Epoch %d/%d  loss=%.4f", epoch, GNN_EPOCHS, loss.item())

    model.eval()
    with torch.no_grad():
        out_dict, emb_dict = model(data.x_dict, data.edge_index_dict)
        
        logits = out_dict['insider']
        proba  = F.softmax(logits, dim=1)[:, 1].numpy()
        preds  = logits.argmax(dim=1).numpy()

        node_embeddings = emb_dict['insider'].numpy()

    y_test     = data['insider'].y[test_mask].numpy()
    preds_test = preds[test_mask.numpy()]
    proba_test = proba[test_mask.numpy()]

    results = evaluate(y_test, preds_test, proba_test, label="HeteroGAT")
    
    return results, node_embeddings

def precision_at_k(y_true: np.ndarray, proba: np.ndarray, k: int = 50) -> float:
    k = min(k, len(y_true))
    top_k_idx = np.argsort(proba)[::-1][:k]
    return y_true[top_k_idx].mean()


def evaluate(y_true: np.ndarray,
             y_pred: np.ndarray,
             proba:  np.ndarray,
             label:  str = "") -> dict:
    f1     = f1_score(y_true, y_pred, zero_division=0)
    auc    = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan")
    prec   = precision_score(y_true, y_pred, zero_division=0)
    p_at_k = precision_at_k(y_true, proba, k=50)

    log.info("  %-12s | F1=%.4f  AUC=%.4f  Prec=%.4f  P@50=%.4f",
             label, f1, auc, prec, p_at_k)
    print(f"\n{'='*50}")
    print(f" {label} — Detailed Report")
    print('='*50)
    print(classification_report(y_true, y_pred,
                                target_names=["Normal", "Suspicious"],
                                zero_division=0))
    print(f"  AUC-ROC     : {auc:.4f}")
    print(f"  Precision@50: {p_at_k:.4f}")

    return {"model": label, "f1": f1, "auc": auc,
            "precision": prec, "precision_at_50": p_at_k}


def print_comparison(xgb_res: dict, gnn_res: dict) -> None:
    print(f"\n{'='*55}")
    print(" MODEL COMPARISON  (delta shows GNN lift over XGBoost)")
    print('='*55)
    metrics = ["f1", "auc", "precision", "precision_at_50"]
    print(f"  {'Metric':<20} {'XGBoost':>10} {'GraphSAGE':>10} {'Delta':>10}")
    print("  " + "-"*50)
    for m in metrics:
        xv, gv = xgb_res[m], gnn_res[m]
        delta = gv - xv if not (np.isnan(xv) or np.isnan(gv)) else float("nan")
        sign  = "+" if delta >= 0 else ""
        print(f"  {m:<20} {xv:>10.4f} {gv:>10.4f} {sign}{delta:>9.4f}")
    print()

def run_pipeline(form4_csv: str, output_dir: str = ".") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_form4(form4_csv)

    tickers   = df["ticker"].unique().tolist()
    prices        = fetch_stock_prices(tickers, max_age_days=10)
    found_tickers = set(prices.keys())
    
    clean_csv_missing_tickers(form4_csv, found_tickers)

    before = len(df)
    df = df[df["ticker"].isin(found_tickers)].copy()

    if df.empty:
        raise ValueError("No data left after yfinance filtering. Check your tickers.")

    df = build_labels(df, prices)
    df = add_flat_features(df, prices)

    enriched_path = out / "enriched_form4.csv"
    df.to_csv(enriched_path, index=False)

    graph_data, insider_index = build_graph(df)

    gnn_results, node_embeddings = run_gnn(graph_data)

    df["gnn_node_id"] = df["insider_name"].map(insider_index)

    emb_dim = node_embeddings.shape[1]
    emb_cols = [f"gnn_emb_{i}" for i in range(emb_dim)]

    emb_df = pd.DataFrame(node_embeddings, columns=emb_cols)
    df = df.join(emb_df, on="gnn_node_id")

    combined_features = FLAT_FEATURE_COLS + emb_cols
    
    xgb_results = run_xgboost(df, feature_cols=combined_features)
    print_comparison(xgb_results, gnn_results)

    summary = pd.DataFrame([xgb_results, gnn_results])
    summary_path = out / "model_comparison.csv"
    summary.to_csv(summary_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insider Trading Detection Pipeline")
    parser.add_argument(
        "--form4_csv",
        required=True,
        help="Path to the pre-cleaned Kaggle Form 4 CSV file",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs",
        help="Directory to save outputs (default: ./outputs)",
    )
    args = parser.parse_args()
    run_pipeline(args.form4_csv, args.output_dir)