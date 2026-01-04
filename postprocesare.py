from pathlib import Path
import pandas as pd
import re


def fix_unicode_escapes(s):
    if not isinstance(s, str):
        return s
    return re.sub(
        r"<U\+([0-9A-Fa-f]{4})>",
        lambda m: chr(int(m.group(1), 16)),
        s
    )


def build_code_to_descr(consumption_path):
    df = pd.read_csv(consumption_path, low_memory=False, encoding="utf-8")
    df.columns = df.columns.str.strip()

    return (
        df[["FOODEX2_INGR_CODE", "FOODEX2_INGR_DESCR"]]
        .dropna()
        .drop_duplicates()
        .set_index("FOODEX2_INGR_CODE")["FOODEX2_INGR_DESCR"]
        .to_dict()
    )


def map_itemset(itemset_str, mapping):
    if pd.isna(itemset_str) or str(itemset_str).strip() == "":
        return ""
    return ", ".join(mapping.get(i, i) for i in str(itemset_str).split(","))


def postprocess_one(rules_path, out_all, out_good, mapping):
    rules = pd.read_csv(rules_path, encoding="utf-8")
    rules.columns = rules.columns.str.strip()

    rules["antecedents_descr"] = rules["antecedents"].apply(
        lambda s: fix_unicode_escapes(map_itemset(s, mapping))
    )
    rules["consequents_descr"] = rules["consequents"].apply(
        lambda s: fix_unicode_escapes(map_itemset(s, mapping))
    )

    rules["antecedents_len"] = rules["antecedents"].apply(
        lambda s: len(str(s).split(",")) if pd.notna(s) else 0
    )

    rules["rule_text"] = "If: " + rules["antecedents_descr"] + " -> Then: " + rules["consequents_descr"]

    rules_sorted = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    rules_sorted.to_csv(out_all, index=False, encoding="utf-8")

    rules_good = rules_sorted[
        (rules_sorted["support"] >= 0.02) &
        (rules_sorted["confidence"] >= 0.6) &
        (rules_sorted["lift"] >= 1.2) &
        (rules_sorted["antecedents_len"] <= 2)
    ]

    rules_good.to_csv(out_good, index=False, encoding="utf-8")

    print("Rules in:", len(rules_sorted), "Rules good:", len(rules_good))


def main():
    in_dir = Path("preprocesare_fisiere_output")
    out_dir = Path("postprocesare_fisiere_output")
    out_dir.mkdir(exist_ok=True)

    mapping = build_code_to_descr("consumption_user.csv")

    postprocess_one(
        in_dir / "rules_fpgrowth.csv",
        out_dir / "rules_fpgrowth_interpreted_all.csv",
        out_dir / "rules_fpgrowth_rules_good.csv",
        mapping
    )

    postprocess_one(
        in_dir / "rules_apriori.csv",
        out_dir / "rules_apriori_interpreted_all.csv",
        out_dir / "rules_apriori_rules_good.csv",
        mapping
    )


if __name__ == "__main__":
    main()
