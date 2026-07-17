import argparse
import copy
import numpy as np

from AP_Bots.exp_datasets import LampDataset, AmazonDataset


SUPPORTED_FEATURES = {"MSWC", "SP", "SUBJ", "SMOG", "ADVU", "ADJU", "PU", "NEF", "DPF", "WF"}

def get_args():

    parser = argparse.ArgumentParser()
    
    parser.add_argument("-d", "--dataset", default="amazon_Grocery_and_Gourmet_Food_2018", type=str)
    parser.add_argument("-k", "--top_k", default=-1, type=int)
    parser.add_argument("-f", "--features", nargs="+", type=str, default=None)
    parser.add_argument("-m", "--models", nargs="+", type=str, default=["GPT-5.4-NANO"])
    parser.add_argument("-r", "--retriever", default="contriever", type=str)
    parser.add_argument("-ce", "--counter_examples", default=None, type=int)
    parser.add_argument("-rs", "--repetition_step", default=1, type=int)
    parser.add_argument("-ob", "--openai_batch", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("-ps", "--prompt_style", default="regular", type=str)
    parser.add_argument("--batch_poll_interval", default=60, type=int)

    return parser.parse_args()

def parse_dataset(dataset):

    if dataset.startswith("lamp"):
        num = int(dataset.split("_")[1])
        data_split = dataset.split("_")[2]
        split = dataset.split("_")[-1]
        return LampDataset(num, data_split, split)
    
    elif dataset.startswith("amazon"):
        year = int(dataset.split("_")[-1])
        category = "_".join(dataset.split("_")[1:-1])
        return AmazonDataset(category, year)
    
    else:
        raise Exception("Dataset not known!")

def parse_args():

    final_feature_list = []

    args = get_args()
    validate_args(args)
    dataset = parse_dataset(args.dataset)

    if args.features:
        final_feature_list = copy.copy(args.features)

    if args.counter_examples:
        final_feature_list.append(f"CE({args.counter_examples})")

    _, retr_texts, retr_gts = dataset.get_retr_data()
    if args.top_k == -1:
        k = get_k(retr_texts if dataset.name == "lamp" else retr_gts, dataset.name)
    else:
        k = args.top_k

    return args, dataset, final_feature_list, k


def validate_args(args):

    if args.batch_poll_interval <= 0:
        raise ValueError("--batch_poll_interval must be a positive integer.")

    if args.features:
        args.features = [feature.upper() for feature in args.features]

        if "BFI" in args.features:
            raise ValueError(
                "Feature 'BFI' is not supported in this reproduction package. "
                "The article reproduction uses SP, SUBJ, SMOG, ADVU, ADJU, PU, NEF, DPF, WF, and CE."
            )

        unsupported_features = sorted(set(args.features) - SUPPORTED_FEATURES)
        if unsupported_features:
            raise ValueError(
                f"Unsupported feature(s): {', '.join(unsupported_features)}. "
                f"Supported features: {', '.join(sorted(SUPPORTED_FEATURES))}."
            )

    if not args.models:
        raise ValueError("At least one model must be provided with --models.")

def get_k(retr_texts, dataset_name):

    mean = []
    for retr_text in retr_texts:
        mean.append(np.mean([len(text.split(" ")) for text in retr_text]))
    mean = np.mean(mean)
    if mean < 50:
        return 50
    else:
        if dataset_name == "amazon":
            return 10
        else:
            return 7
