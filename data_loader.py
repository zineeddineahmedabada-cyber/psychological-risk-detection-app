import json
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PORTABLE DEPLOYMENT DATA PATH
# --------------------------------------------------

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = APP_ROOT / "deployment_data"


def load_json(filename):
    path = DATA_DIR / filename

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(filename):
    return pd.read_csv(DATA_DIR / filename)


# --------------------------------------------------
# EXPERIMENTAL RESULTS
# --------------------------------------------------

def load_all_results():

    return {
        "TF-IDF": load_json("tfidf_test_metrics.json"),
        "DistilBERT": load_json("distilbert_test_metrics.json"),
        "LLaMA 3": load_json("llama_3_test_metrics.json")
    }


def load_comparison():
    return load_csv("final_test_comparison.csv")


def load_error_summary():
    return load_csv("test_error_summary.csv")


def load_qualitative_summary():
    return load_json("qualitative_error_summary.json")


# --------------------------------------------------
# DASHBOARD DATA PREPARATION
# --------------------------------------------------

def get_dashboard_summary(results):

    summary = []

    for model_name, data in results.items():

        overall = data["overall"]

        summary.append({
            "Model": model_name,
            "Macro-F1": overall["macro_f1"],
            "Micro-F1": overall["micro_f1"],
            "Subset Accuracy": overall["subset_accuracy"],
            "Test Posts": data["number_of_posts"]
        })

    return pd.DataFrame(summary)


def get_label_metrics(results):

    rows = []

    for model_name, data in results.items():

        for label, metrics in data["labels"].items():

            rows.append({
                "Model": model_name,
                "Label": label,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "Average Precision": metrics["average_precision"],
                "Support": metrics["support"]
            })

    return pd.DataFrame(rows)


def get_confusion_matrices(results):

    matrices = {}

    for model_name, data in results.items():

        matrices[model_name] = {}

        for label, metrics in data["confusion_matrices"].items():

            matrices[model_name][label] = metrics["matrix"]

    return matrices
