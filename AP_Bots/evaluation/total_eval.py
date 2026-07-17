import json
import os
import sys

from evaluate import load
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from AP_Bots.utils.file_utils import parse_filename

from AP_Bots.utils.argument_parser import parse_args
from AP_Bots.utils.output_parser import parse_react_output, parse_r1_output

_, dataset, _, _ = parse_args()

preds_dir = os.path.join("files", "preds")
out_dir = os.path.join("evaluation", "files", "total")
os.makedirs(out_dir, exist_ok=True)

out_gts = dataset.get_gts()
all_res = []
cols = ["model", "features", "retriever", "RS", "k", "PS"]

rouge = load("rouge")
bleu = load("bleu")
meteor = load("meteor")
cols.extend(["rouge1", "rouge2", "rougeL", "rougeLsum", "bleu", "meteor"])

for file in sorted(os.listdir(preds_dir)):

    if file.startswith(dataset.tag) and file.endswith(".json") and not file.endswith(".batch.json"):

        with open(os.path.join(preds_dir, file), "r") as f:
            pred_payload = json.load(f)

        if "golds" not in pred_payload:
            print(f"Skipping non-prediction JSON file: {file}")
            continue

        preds = pred_payload["golds"]
        preds = [p["output"] for p in preds]

        if len(preds) != len(out_gts):
            continue
        try:
            parse_filename(file, dataset.tag)
        except Exception as e:
            print("ERRO NO ARQUIVO:", file)
            print("ERRO:", e)
            raise
        params = parse_filename(file, dataset.tag)
        print(f"Model: {params['model']}, Retriever: {params['retriever']}, Features: {params['features']}, RS: {params['RS']}, K: {params['k']}, PS: {params['PS']}")

        if params["PS"] == "react":
            preds = [parse_react_output(p) for p in preds]

        if params["model"].startswith("R1"):
            preds = [parse_r1_output(p)[1] for p in preds]

        rouge_results = rouge.compute(predictions=preds, references=out_gts)
        bleu_results = bleu.compute(predictions=preds, references=[[gt] for gt in out_gts])
        meteor_results = meteor.compute(predictions=preds, references=[[gt] for gt in out_gts])
        res_dict = params | rouge_results
        res_dict["bleu"] = bleu_results["bleu"]
        res_dict["meteor"] = meteor_results["meteor"]
        
        all_res.append(res_dict)

df = pd.DataFrame(all_res)
if df.empty:
    raise RuntimeError(f"No complete prediction files found in '{preds_dir}' for dataset '{dataset.tag}'.")

df = df[cols]
df = df.round(dict([(c, 4) for c in df.columns if df[c].dtype == "float64"]))
df.to_csv(os.path.join(out_dir, f"eval_{dataset.tag}.csv"), index=False, columns=cols)
