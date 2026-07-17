import ast
import json
import os
import random
import re
import time


BATCH_TERMINAL_STATES = {"completed", "failed", "cancelled", "expired"}


def list_files_in_directory(root_dir):

    file_list = []
    for root, _, files in os.walk(root_dir):
        for file in files:
            file_list.append(os.path.join(root, file))

    return file_list


def shuffle_lists(list1, list2):

    zipped_list = list(zip(list1, list2))
    random.shuffle(zipped_list)
    list1_shuffled, list2_shuffled = zip(*zipped_list)
    list1_shuffled = list(list1_shuffled)
    list2_shuffled = list(list2_shuffled)

    return list1_shuffled, list2_shuffled


def _parse_feature_string(features):

    if features in {"None", "", "[]"}:
        return "None"

    try:
        parsed = ast.literal_eval(features)
    except (SyntaxError, ValueError):
        return features

    if isinstance(parsed, list):
        return ":".join(parsed) if parsed else "None"

    return str(parsed)


def parse_filename(file, dataset_tag):

    if file.endswith(".json"):
        params = file[len(dataset_tag) + 1:-5].split("_")
    else:
        params = file[len(dataset_tag) + 1:].split("_")

    k = re.findall(r"\((.*?)\)", params[4])[0]
    retriever = params[2]
    features = _parse_feature_string(params[1])
    model = params[0]
    rs = re.findall(r"\((.*?)\)", params[3])[0]

    if len(params) > 5:
        ps = re.findall(r"\((.*?)\)", params[5])[0]
    else:
        ps = "regular"

    return {"model": model, "retriever": retriever, "features": features, "RS": rs, "k": k, "PS": ps}


def build_task_name(dataset):

    return f"LaMP_{dataset.num}" if dataset.name == "lamp" else dataset.tag


def read_jsonl(path):

    rows = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(obj, file)


def load_batch_sidecar(sidecar_path):

    if not os.path.exists(sidecar_path):
        return None

    with open(sidecar_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_batch_sidecar(sidecar_path, payload):

    write_json(sidecar_path, payload)


def _batch_to_sidecar(batch, existing_payload, input_path):

    payload = dict(existing_payload or {})
    payload.update(
        {
            "batch_id": batch.id,
            "input_file_id": batch.input_file_id,
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "status": batch.status,
            "input_path": input_path,
        }
    )
    return payload


def oai_get_or_create_file(client, filename):

    files = client.files.list()
    existing_file = next((file for file in files if file.filename == filename), None)

    if existing_file:
        print(f"File '{filename}' already exists. File ID: {existing_file.id}")
        return existing_file.id

    with open(filename, "rb") as file_data:
        new_file = client.files.create(file=file_data, purpose="batch")

    print(f"File '{filename}' created. File ID: {new_file.id}")
    return new_file.id


def oai_submit_or_resume_batch(client, input_file_id, input_path, sidecar_path, model_name):

    sidecar = load_batch_sidecar(sidecar_path)
    if sidecar and sidecar.get("batch_id"):
        batch = client.batches.retrieve(sidecar["batch_id"])
        if batch.input_file_id != input_file_id:
            raise RuntimeError(
                f"Existing batch sidecar points to input file '{batch.input_file_id}', expected '{input_file_id}'. "
                "Remove the sidecar if you want to recreate the batch."
            )
        updated_sidecar = _batch_to_sidecar(batch, sidecar, input_path)
        updated_sidecar["model"] = model_name
        save_batch_sidecar(sidecar_path, updated_sidecar)
        print(f"Resuming batch {batch.id} with status '{batch.status}'.")
        return batch

    batch = client.batches.create(
        input_file_id=input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    sidecar_payload = _batch_to_sidecar(batch, {}, input_path)
    sidecar_payload["model"] = model_name
    save_batch_sidecar(sidecar_path, sidecar_payload)
    print(f"Created batch job {batch.id}.")
    return batch


def oai_wait_for_batch_completion(client, batch_id, sidecar_path, poll_interval):

    last_status = None

    while True:
        batch = client.batches.retrieve(batch_id)
        sidecar = load_batch_sidecar(sidecar_path) or {}
        sidecar = _batch_to_sidecar(batch, sidecar, sidecar.get("input_path"))
        save_batch_sidecar(sidecar_path, sidecar)

        if batch.status != last_status:
            print(f"Batch {batch.id} status: {batch.status}")
            last_status = batch.status

        if batch.status in BATCH_TERMINAL_STATES:
            if batch.status != "completed":
                raise RuntimeError(
                    f"Batch {batch.id} finished with status '{batch.status}'. "
                    f"Check '{sidecar_path}' for the recorded IDs."
                )
            return batch

        time.sleep(poll_interval)


def _extract_message_content(body):

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI batch response does not contain any choices.")

    message = choices[0].get("message") or {}
    content = message.get("content")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        merged = "".join(parts).strip()
        if merged:
            return merged

    raise RuntimeError("Unable to extract assistant content from OpenAI batch response.")


def oai_download_batch_to_json(client, jsonl_path, output_file_id, output_path, task_name):

    if not output_file_id:
        raise RuntimeError("Batch completed without an output file ID.")

    batch_requests = read_jsonl(jsonl_path)
    output_text = client.files.content(output_file_id).text
    output_rows = [json.loads(line) for line in output_text.splitlines() if line.strip()]

    responses_by_id = {}
    for row in output_rows:
        custom_id = row.get("custom_id")
        if not custom_id:
            raise RuntimeError("Batch output contains a row without custom_id.")
        responses_by_id.setdefault(custom_id, []).append(row)

    merged_res = []
    for request in batch_requests:
        custom_id = request["custom_id"]
        matches = responses_by_id.get(custom_id, [])

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one response for custom_id '{custom_id}', found {len(matches)}."
            )

        match = matches[0]
        if match.get("error") is not None:
            raise RuntimeError(f"Batch response for custom_id '{custom_id}' contains an error: {match['error']}")

        response = match.get("response") or {}
        status_code = response.get("status_code")
        if status_code != 200:
            raise RuntimeError(
                f"Batch response for custom_id '{custom_id}' returned status code {status_code}."
            )

        body = response.get("body") or {}
        merged_res.append(
            {
                "id": custom_id,
                "prompt": request["body"]["messages"],
                "output": _extract_message_content(body),
                "model_inf_time": "n/a",
            }
        )

    write_json(output_path, {"task": task_name, "golds": merged_res})
