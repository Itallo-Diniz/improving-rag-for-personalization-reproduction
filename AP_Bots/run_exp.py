import json
import os
import sys
import time

import torch

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from AP_Bots.feature_processor import FeatureProcessor
from AP_Bots.models import LLM
from AP_Bots.prompts import prepare_res_prompt
from AP_Bots.retriever import Retriever
from AP_Bots.utils.argument_parser import parse_args
from AP_Bots.utils.file_utils import (
    build_task_name,
    load_batch_sidecar,
    oai_download_batch_to_json,
    oai_get_or_create_file,
    oai_submit_or_resume_batch,
    oai_wait_for_batch_completion,
    save_batch_sidecar,
)


args, dataset, final_feature_list, k = parse_args()
BASE_MAX_NEW_TOKENS = 128
pred_path = os.path.join("files", "preds")
os.makedirs(pred_path, exist_ok=True)

queries, _, _ = dataset.get_retr_data()
ids = dataset.get_ids() if dataset.name == "lamp" else list(range(len(queries)))
task_name = build_task_name(dataset)

retriever = Retriever(dataset, args.retriever)
all_context = retriever.get_context(k)

prepared_features = None
if args.features:
    feature_processor = FeatureProcessor(dataset)
    prepared_features = feature_processor.prepare_features(args.features)

all_ce_examples = None
if args.counter_examples:
    ce_k = 3 if k == 50 else 1
    all_ce_examples = retriever.contrastive_retrieval(args.counter_examples, ce_k)


def get_model_params(model_name):

    if not model_name.endswith("70B"):
        return None

    print("70B model, using quantization!")
    return {
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        }
    }


def build_prompt_for_index(index, llm):

    query = queries[index]
    if dataset.name == "amazon":
        query_rating, _ = dataset.get_ratings(index)
        query = f"{query}\nRating:\n{query_rating}"

    features = prepared_features[index] if prepared_features else None
    ce_examples = all_ce_examples[index] if all_ce_examples else None
    prompt = prepare_res_prompt(
        dataset,
        query,
        llm,
        examples=all_context[index],
        features=features,
        counter_examples=ce_examples,
        repetition_step=args.repetition_step,
    )
    return [{"role": "user", "content": prompt}]


def write_batch_input_file(batch_input_path, llm, max_new_tokens):

    with open(batch_input_path, "w", encoding="utf-8") as file:
        for index in range(len(queries)):
            prompt = build_prompt_for_index(index, llm)
            request = {
                "custom_id": str(ids[index]),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": llm.repo_id,
                    "messages": prompt,
                    "max_completion_tokens": max_new_tokens,
                },
            }
            file.write(json.dumps(request) + "\n")


def run_openai_batch(llm, model_name, exp_name, out_path, max_new_tokens):

    batch_input_path = os.path.join(pred_path, f"{exp_name}.jsonl")
    sidecar_path = os.path.join(pred_path, f"{exp_name}.batch.json")
    sidecar = load_batch_sidecar(sidecar_path)

    if sidecar and not os.path.exists(batch_input_path):
        raise RuntimeError(
            f"Found batch sidecar '{sidecar_path}' but missing batch input file '{batch_input_path}'. "
            "Remove the sidecar and rerun if you want to recreate the batch."
        )

    if sidecar is None:
        write_batch_input_file(batch_input_path, llm, max_new_tokens)

    input_file_id = oai_get_or_create_file(llm.model, batch_input_path)
    batch = oai_submit_or_resume_batch(llm.model, input_file_id, batch_input_path, sidecar_path, model_name)
    batch = oai_wait_for_batch_completion(llm.model, batch.id, sidecar_path, args.batch_poll_interval)
    oai_download_batch_to_json(llm.model, batch_input_path, batch.output_file_id, out_path, task_name)

    sidecar = load_batch_sidecar(sidecar_path) or {}
    sidecar["materialized_output"] = out_path
    sidecar["status"] = batch.status
    save_batch_sidecar(sidecar_path, sidecar)


def run_standard_generation(llm, out_path, max_new_tokens):

    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as file:
            all_res = json.load(file)["golds"]
    else:
        all_res = []

    if len(all_res) == len(queries):
        print("Experiment for this LLM is already concluded!")
        return

    print(f"Starting from sample no. {len(all_res)}")
    start_time = time.time()

    for index in range(len(all_res), len(queries)):
        prompt = build_prompt_for_index(index, llm)
        start_bot_time = time.time()
        res = llm.generate(prompt, gen_params={"max_new_tokens": max_new_tokens})
        end_bot_time = time.time()

        all_res.append(
            {
                "id": ids[index],
                "output": res,
                "prompt": prompt,
                "model_inf_time": round(end_bot_time - start_bot_time, 2),
            }
        )

        if (index + 1) % 500 == 0 or (index + 1) == len(queries):
            print(index + 1)
            with open(out_path, "w", encoding="utf-8") as file:
                json.dump({"task": task_name, "golds": all_res}, file)

        sys.stdout.flush()

    end_time = time.time()
    print(f"Took {(end_time - start_time) / 3600} hours!")


print(
    f"Running experiments for {dataset.tag} with Features: {final_feature_list}, "
    f"Retriever: {args.retriever}, Repetition Step: {args.repetition_step} and K: {k}"
)
sys.stdout.flush()

for model_name in args.models:
    exp_name = f"{dataset.tag}_{model_name}_{final_feature_list}_{args.retriever}_RS({args.repetition_step})_K({k})"
    out_path = os.path.join(pred_path, f"{exp_name}.json")

    print(model_name)
    model_params = get_model_params(model_name)
    llm = LLM(model_name=model_name, model_params=model_params)
    print(f"Using repo_id: {llm.repo_id}")

    max_new_tokens = BASE_MAX_NEW_TOKENS * 20 if model_name.startswith("DEEPSEEK") else BASE_MAX_NEW_TOKENS

    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as file:
            existing_res = json.load(file)["golds"]
        if len(existing_res) == len(queries):
            print("Experiment for this LLM is already concluded!")
            continue
        if args.openai_batch and llm.family == "GPT":
            raise RuntimeError(
                "OpenAI batch mode only supports full-dataset execution. "
                f"Found partial output in '{out_path}'. Remove it before rerunning with --openai_batch."
            )

    if args.openai_batch and llm.family == "GPT":
        start_time = time.time()
        run_openai_batch(llm, model_name, exp_name, out_path, max_new_tokens)
        end_time = time.time()
        print(f"Took {(end_time - start_time) / 3600} hours!")
        del llm
        torch.cuda.empty_cache()
        continue

    run_standard_generation(llm, out_path, max_new_tokens)
    del llm
    torch.cuda.empty_cache()
