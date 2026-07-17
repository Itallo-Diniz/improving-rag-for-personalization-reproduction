## Original Work

This repository is a reproduction package for the experiments presented in the paper *Improving RAG for Personalization with Author Features and Contrastive Examples*.

- Paper: [https://arxiv.org/abs/2504.08745](https://dl.acm.org/doi/10.1007/978-3-031-88714-7_40)
- Original repository: https://github.com/myazann/AP-Bots/tree/main

This reproduction package was adapted from the authors' original codebase and reduced to the minimum pipeline required for experiment execution and evaluation.

## Citation

```bibtex
@inproceedings{10.1007/978-3-031-88714-7_40,
author = {Yazan, Mert and Verberne, Suzan and Situmeang, Frederik},
title = {Improving RAG for Personalization with Author Features and Contrastive Examples},
year = {2025},
isbn = {978-3-031-88713-0},
publisher = {Springer-Verlag},
address = {Berlin, Heidelberg},
url = {https://doi.org/10.1007/978-3-031-88714-7_40},
doi = {10.1007/978-3-031-88714-7_40},
abstract = {Personalization with retrieval-augmented generation (RAG) often fails to capture fine-grained features of authors, making it hard to identify their unique traits. To enrich the RAG context, we propose providing Large Language Models (LLMs) with author-specific features, such as average sentiment polarity and frequently used words, in addition to past samples from the author’s profile. We introduce a new feature called Contrastive Examples: documents from other authors are retrieved to help LLM identify what makes an author’s style unique in comparison to others. Our experiments show that adding a couple of sentences about the named entities, dependency patterns, and words a person uses frequently significantly improves personalized text generation. Combining features with contrastive examples boosts the performance further, achieving a relative 15\% improvement over baseline RAG while outperforming the benchmarks. Our results show the value of fine-grained features for better personalization, while opening a new research dimension for including contrastive examples as a complement with RAG. We release our code publicly ().},
booktitle = {Advances in Information Retrieval: 47th European Conference on Information Retrieval, ECIR 2025, Lucca, Italy, April 6-10, 2025, Proceedings, Part III},
pages = {408--416},
numpages = {9},
keywords = {Personalization, Retrieval Augmented Generation, Personalized Text Generation, Contrastive Examples},
location = {Lucca, Italy}
}
```

Original codebase:
https://github.com/myazann/AP-Bots/tree/main
# AP-Bots Reproduction Package

Pacote mínimo para reproduzir os experimentos do artigo `Improving RAG for Personalization with Author Features and Contrastive Examples`.

## Objetivo

Este repositório foi reduzido ao pipeline necessário para:

- executar os experimentos de geração personalizada
- baixar e materializar automaticamente resultados de batch OpenAI
- avaliar as predições geradas

Tudo que não participa desse fluxo foi removido.

## Estrutura

O projeto usa `AP_Bots/` como pacote fonte principal.

```text
AP_Bots/
  evaluation/        scripts de avaliação
  utils/             parsing de argumentos e utilitários
  exp_datasets.py    carregamento e download dos datasets
  feature_processor.py
  model_config.cfg
  models.py
  prompts.py
  retriever.py
  run_exp.py         ponto de entrada principal do experimento
requirements.txt
README.md
```

Artefatos gerados em runtime:

- `files/datasets`
- `files/features`
- `files/retrieval_res`
- `files/preds`
- `evaluation/files/total`

Esses diretórios não são versionados.

## Requisitos

- Python `>=3.10`
- CUDA, se você for rodar modelos locais em GPU

Instalação:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

O que cada comando faz:

- `pip install -r requirements.txt`: instala as dependências Python do projeto.
- `python -m spacy download en_core_web_sm`: baixa o modelo spaCy necessário para features linguísticas como `NEF` e `DPF`.

Os comandos de experimento e avaliação devem ser executados a partir da raiz deste repositório.

## Variáveis de ambiente

Defina apenas as que correspondem aos provedores que você realmente vai usar:

```bash
export OPENAI_API_KEY=...
export HF_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...
export GROQ_API_KEY=...
export DEEPSEEK_API_KEY=...
```

## Datasets suportados

- LaMP: `lamp_{dataset_num}_{data_split}_{split}`
  - Exemplos: `lamp_4_dev_user`, `lamp_5_dev_time`, `lamp_7_dev_user`

### Como os dados são obtidos

- Os datasets LaMP são baixados automaticamente a partir dos endpoints públicos usados pelo benchmark quando ainda não existem em `files/datasets`.
- Features derivadas e índices de retrieval também são gerados automaticamente e armazenados em `files/features` e `files/retrieval_res`.

Ou seja: o repositório não carrega os dados versionados; ele carrega o código necessário para obtê-los e processá-los.

## Executando experimentos

Exemplo do experimento usado na reprodução:

```bash
python3 AP_Bots/run_exp.py -d lamp_7_dev_user -k 50 -f WF -ce 3 -ob -m GPT-5.4-NANO
```

Argumentos principais:

- `-d, --dataset`: dataset a ser executado
- `-k, --top_k`: número de exemplos recuperados; `-1` usa a heurística do código
- `-f, --features`: features do autor suportadas
- `-ce, --counter_examples`: número de autores contrastivos
- `-r, --retriever`: retriever usado no RAG
- `-m, --models`: um ou mais modelos do `AP_Bots/model_config.cfg`
- `-ob, --openai_batch`: ativa o modo batch síncrono para modelos OpenAI
- `--batch_poll_interval`: intervalo, em segundos, entre consultas de status do batch

Features suportadas neste pacote:

- `MSWC`
- `SP`
- `SUBJ`
- `SMOG`
- `ADVU`
- `ADJU`
- `PU`
- `NEF`
- `DPF`
- `WF`

`BFI` não faz parte deste pacote de reprodução.

## Batch OpenAI

Quando `--openai_batch` é usado com um modelo da família `GPT`, o `run_exp.py`:

1. gera o arquivo `.jsonl` do experimento
2. cria ou retoma o batch OpenAI
3. consulta o status até atingir estado terminal
4. baixa o resultado
5. materializa automaticamente o arquivo final `.json` em `files/preds`

Arquivos auxiliares do batch:

- `<exp_name>.jsonl`: payload enviado ao batch
- `<exp_name>.batch.json`: metadados para retomada

Se o processo for interrompido, basta rodar o mesmo comando novamente. O script retoma o batch a partir do sidecar.

## Avaliação

Exemplo:

```bash
python3 AP_Bots/evaluation/total_eval.py -d lamp_7_dev_user
```

O script lê todos os `.json` completos em `files/preds` para o dataset informado e grava:

```bash
evaluation/files/total/eval_<dataset>.csv
```

## O que esperar da reprodução

Uma reprodução bem-sucedida deve produzir:

- um arquivo de predições final em `files/preds/<exp_name>.json`
- se `--openai_batch` for usado, também:
  - `files/preds/<exp_name>.jsonl`
  - `files/preds/<exp_name>.batch.json`
- um arquivo de avaliação em `evaluation/files/total/eval_<dataset>.csv`


## Observações

- O modo batch OpenAI só é suportado para execução do dataset completo.
- O pacote foi reduzido ao pipeline de experimento e avaliação; chatbot, notebooks e análises auxiliares foram removidos.
