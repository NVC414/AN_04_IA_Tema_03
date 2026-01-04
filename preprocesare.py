import time
from collections import Counter
from pathlib import Path
import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


def perf_now():
    # functie mica ca sa masuram timpii de rulare
    return time.perf_counter()


def build_transactions(df, item_col):
    # o tranzactie = persoana + runda + zi

    df = df.copy()

    # eliminam randurile care nu pot forma o tranzactie valida
    df = df.dropna(subset=["h", "ROUND", item_col])

    # incercam sa folosim data reala (zi/luna/an) daca exista
    date_cols = ["CONSUMPTION_DAY", "CONSUMPTION_MONTH", "CONSUMPTION_YEAR"]
    has_date_cols = all(c in df.columns for c in date_cols)

    # convertim partile de data in numeric ca sa putem detecta lipsurile
    if has_date_cols:
        for c in date_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # survey_day este fallback daca nu avem data completa
    if "SURVEY_DAY" in df.columns:
        df["SURVEY_DAY"] = pd.to_numeric(df["SURVEY_DAY"], errors="coerce")

    # verificam ce randuri au data completa
    if has_date_cols:
        full_date = df[date_cols].notna().all(axis=1)
    else:
        full_date = pd.Series(False, index=df.index)

    df["DATE_KEY"] = None

    # daca avem zi/luna/an, construim cheia yyyy-mm-dd
    if has_date_cols and full_date.any():
        df.loc[full_date, "DATE_KEY"] = (
            df.loc[full_date, "CONSUMPTION_YEAR"].astype("Int64").astype(str) + "-" +
            df.loc[full_date, "CONSUMPTION_MONTH"].astype("Int64").astype(str) + "-" +
            df.loc[full_date, "CONSUMPTION_DAY"].astype("Int64").astype(str)
        )

    # daca nu avem data completa, folosim survey_day sau "na"
    fallback = df["DATE_KEY"].isna()
    if "SURVEY_DAY" in df.columns and df["SURVEY_DAY"].notna().any():
        df.loc[fallback, "DATE_KEY"] = "S" + df.loc[fallback, "SURVEY_DAY"].astype("Int64").astype(str)
    else:
        df.loc[fallback, "DATE_KEY"] = "NA"

    # id-ul final al tranzactiei
    df["TRANSACTION_ID"] = (
        df["h"].astype("Int64").astype(str) + "_" +
        df["ROUND"].astype("Int64").astype(str) + "_" +
        df["DATE_KEY"].astype(str)
    )

    # grupam ingredientele intr-un set per tranzactie
    baskets = (
        df.groupby("TRANSACTION_ID")[item_col]
          .apply(lambda x: set(x.dropna()))
    )

    # pastram doar cosurile ne-goale
    return baskets[baskets.map(len) > 0]


def filter_items_by_support(baskets, min_support):
    # eliminam itemii prea rari ca sa nu explodeze combinatiile
    n_tx = len(baskets)
    min_count = max(1, int(min_support * n_tx))

    # numaram in cate tranzactii apare fiecare item
    counts = Counter(item for basket in baskets for item in basket)

    # pastram doar itemii suficient de frecventi
    keep = {item for item, cnt in counts.items() if cnt >= min_count}

    # filtram fiecare cos
    filtered = baskets.apply(lambda b: b & keep)

    # eliminam cosurile care au ramas goale
    return filtered[filtered.map(len) > 0]


def baskets_to_onehot(baskets_list):
    # transformam lista de cosuri in matrice one-hot (0/1)
    te = TransactionEncoder()
    arr = te.fit(baskets_list).transform(baskets_list)
    return pd.DataFrame(arr, columns=te.columns_)


def tidy_rules(rules_df):
    # transformam seturile in string-uri si sortam regulile
    if rules_df.empty:
        return rules_df

    out = rules_df.copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: ",".join(sorted(map(str, s))))
    out["consequents"] = out["consequents"].apply(lambda s: ",".join(sorted(map(str, s))))

    cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    return out[[c for c in cols if c in out.columns]].sort_values(
        ["lift", "confidence", "support"], ascending=False
    )


def mine(onehot, min_support, min_confidence):
    # rulam fpgrowth si apriori pe aceleasi date

    t0 = perf_now()
    fp_itemsets = fpgrowth(onehot, min_support=min_support, use_colnames=True)
    t1 = perf_now()

    t2 = perf_now()
    ap_itemsets = apriori(onehot, min_support=min_support, use_colnames=True)
    t3 = perf_now()

    t4 = perf_now()
    fp_rules = association_rules(fp_itemsets, metric="confidence", min_threshold=min_confidence)
    t5 = perf_now()

    t6 = perf_now()
    ap_rules = association_rules(ap_itemsets, metric="confidence", min_threshold=min_confidence)
    t7 = perf_now()

    return fp_itemsets, ap_itemsets, fp_rules, ap_rules, t1 - t0, t3 - t2, t5 - t4, t7 - t6


def main():
    # folderul de output pentru preprocesare + mining
    out_dir = Path("preprocesare_fisiere_output")
    out_dir.mkdir(exist_ok=True)

    # parametri principali
    min_support_mining = 0.005
    min_confidence = 0.6

    # citim fisierul mare
    df = pd.read_csv("consumption_user.csv", low_memory=False, encoding="utf-8")
    df.columns = df.columns.str.strip()

    # construim cosurile si filtram itemii
    baskets = build_transactions(df, "FOODEX2_INGR_CODE")
    baskets_f = filter_items_by_support(baskets, min_support_mining)

    # one-hot encoding
    onehot = baskets_to_onehot(baskets_f.tolist())

    # rulam algoritmii
    fp_i, ap_i, fp_r, ap_r, t_fp_i, t_ap_i, t_fp_r, t_ap_r = mine(
        onehot, min_support_mining, min_confidence
    )

    # salvam rezultatele (don forget use u8 because of c)
    tidy_rules(fp_r).to_csv(out_dir / "rules_fpgrowth.csv", index=False, encoding="utf-8")
    tidy_rules(ap_r).to_csv(out_dir / "rules_apriori.csv", index=False, encoding="utf-8")
    fp_i.to_csv(out_dir / "itemsets_fpgrowth.csv", index=False, encoding="utf-8")
    ap_i.to_csv(out_dir / "itemsets_apriori.csv", index=False, encoding="utf-8")

    print("preprocesare terminata")
    print("tranzactii:", len(baskets))
    print("tranzactii dupa filtrare:", len(baskets_f))
    print("onehot shape:", onehot.shape)
    print("timp fpgrowth itemsets:", round(t_fp_i, 3))
    print("timp apriori itemsets:", round(t_ap_i, 3))


if __name__ == "__main__":
    main()
