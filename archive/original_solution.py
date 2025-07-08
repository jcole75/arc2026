

### File: ../../solutions/michod-test-time-pipeline-edeefc.ipynb ###


### CODE CELL ###
import time
import json
import os
import shutil
import tqdm
import torch
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, AutoTokenizer, T5TokenizerFast, T5Tokenizer, AutoModelForSeq2SeqLM
from datasets import Dataset
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import pandas as pd
import numpy as np
from itertools import permutations, combinations
from random import seed, shuffle, sample, choice, randint, uniform
from torch.cuda import empty_cache

### CODE CELL ###
start_time = time.time()
total_time = 12 * 60 * 60

### CODE CELL ###
def shape(g):
    return (len(g), len(g[0]))

def is_grid(grid):
    try:
        assert isinstance(grid, list)
        assert 0 < len(grid) <= 30
        assert all(isinstance(r, list) for r in grid)
        assert all(0 < len(r) <= 30 for r in grid)
        assert len(set(len(r) for r in grid)) == 1
        assert all(all(isinstance(x, int) for x in r) for r in grid)
        assert all(all(0 <= x <= 9 for x in r) for r in grid)
        return True
    except:
        return False

### CODE CELL ###
def get_data(data_path):
    with open(data_path, 'r') as fp:
        data = json.load(fp)
    train_data = dict()
    for k, v in data.items():
        for idx, test_ex in enumerate(v['test']):
            name = f'{k}_{idx}'
            task = {'train': v['train'], 'test': [{'input': test_ex['input']}]}
            train_data[name] = task
    return train_data


def load_tokenizer(model_to_use):
    for tokenizer_class in [AutoTokenizer, T5Tokenizer, T5TokenizerFast]:
        try:
            tokenizer = tokenizer_class.from_pretrained(model_to_use)
            return tokenizer
        except:
            pass

def get_model(model_path):
    tokenizer = load_tokenizer(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _ = model.to(device)
    _ = model.eval()
    return model, tokenizer, device

### CODE CELL ###
def grid_to_string(grid):
    return ' '.join([''.join([str(e) for e in r]) for r in grid])

def output_prefix(grid):
    outputnums = []
    for r in grid:
        for sym in r:
            if sym not in outputnums:
                outputnums.append(sym)
    outputnums = ''.join([str(sym) for sym in outputnums])
    h, w = shape(grid)
    totsiz = w * h + h - 1
    return f'{totsiz} {h} {w} {outputnums} '

def makeprompt(task):
    prompt = 'solve: train'
    for idx, ex in enumerate(task['train']):
        prompt += f' input{idx+1} ' + grid_to_string(ex['input']) + f' output{idx+1} ' + output_prefix(ex['output']) + grid_to_string(ex['output']) + '.'
    prompt += ' test tinput1 ' + grid_to_string(task['test'][0]['input']) + ' toutput1 '
    return prompt

def output_to_string(x):
    return ' '.join(x.strip().split('.')[0].split(' ')[4:])

def output_to_grid(x):
    try:
        grid_str = output_to_string(x)
        y = [[int(e) for e in r] for r in grid_str.split(' ')]
        assert is_grid(y)
        return y
    except:
        return [[randint(0, 9)]]

### CODE CELL ###
def multipredict(model, tokenizer, device, inputs, top_k=50, top_p=95, is_large=False):
    if len(inputs) == 0:
        return []
    prompts = [makeprompt(i) for i in inputs]
    #input_ids = tokenizer(prompts, return_tensors="pt", padding=[True, 'max_length'][is_large], truncation=True, **([dict(), {'max_length': 1900}][is_large])).input_ids.to(device)
    input_ids = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, **([dict(), {'max_length': 1900}][is_large])).input_ids.to(device)
    output_sequences = model.generate(input_ids, max_length=600, temperature=0.0, top_k=top_k, top_p=top_p, early_stopping=True, do_sample=False)
    generated_texts = [tokenizer.decode(sequence, skip_special_tokens=True) for sequence in output_sequences]
    predictions = [output_to_grid(generated_text) for generated_text in generated_texts]
    return predictions

### CODE CELL ###
def identity(grid): return grid
def rot90(grid): return list(list(r) for r in zip(*grid[::-1]))
def rot180(grid): return list(list(row[::-1]) for row in grid[::-1])
def rot270(grid): return list(list(row[::-1]) for row in zip(*grid[::-1]))[::-1]
def hmirror(grid): return grid[::-1]
def vmirror(grid): return list(row[::-1] for row in grid)
def dmirror(grid): return list(list(row) for row in zip(*grid))
def cmirror(grid): return list(list(row) for row in zip(*(r[::-1] for r in grid[::-1])))

def get_symbols(task):
    palette = set()
    grids = []
    for example in task['train']:
        grids.append(example['input'])
        grids.append(example['output'])
    grids.append(task['test'][0]['input'])
    for grid in grids:
        for row in grid:
            for symbol in row:
                palette.add(symbol)
    palette = list(palette)
    return palette


def get_colmaps(n_cols, n_needed):
    base_numbers = list(range(10))
    colmaps = []
    while len(colmaps) < n_needed:
        colmap = sample(base_numbers, n_cols)
        if colmap not in colmaps:
            colmaps.append(colmap)
    return colmaps

def make_dec(geom_dec, colmapper_inv):
    def dec(grid):
        return geom_dec([[colmapper_inv[sym] for sym in row] for row in grid])
    return dec
    
geom_edm = list(zip(
    [identity, rot90, rot180, rot270, hmirror, vmirror, cmirror, dmirror],
    [identity, rot270, rot180, rot90, hmirror, vmirror, cmirror, dmirror]
))


from math import factorial

def get_n_augs(task, n):
    n_geom_augs = 8
    geom_augs_indices = [i%n_geom_augs for i in range(n)]
    shuffle(geom_augs_indices)
    demo_indices_arr = list(permutations(list(range(len(task['train'])))))
    n_experm_augs = len(demo_indices_arr)
    demo_augs_indices = [i%n_experm_augs for i in range(n)]
    shuffle(demo_indices_arr)
    pre_symbols = get_symbols(task)
    n_pre_symbols = len(pre_symbols)
    pre_symbols_delta = [i for i in range(10) if i not in pre_symbols]
    if factorial(10)/factorial(10-n_pre_symbols)>n:
        colmaps = get_colmaps(n_pre_symbols, n)
    else:
        pre_symbols = list(range(10))
        colmaps = get_colmaps(10, n)
    shuffle(colmaps)
    tasks_auged_arr = []
    dec_arr = []
    for aug_idx in range(n):
        geom_enc, geom_dec = geom_edm[geom_augs_indices[aug_idx]]
        demo_indices = list(demo_indices_arr[demo_augs_indices[aug_idx]])
        post_symbols = list(colmaps[aug_idx])
        post_symbols_delta = [i for i in range(10) if i not in post_symbols]
        colmapper = {s: c for s, c in zip(pre_symbols+pre_symbols_delta, post_symbols+post_symbols_delta)}
        colmapper_inv = {c: s for s, c in zip(pre_symbols+pre_symbols_delta, post_symbols+post_symbols_delta)}
        dec = make_dec(geom_dec, colmapper_inv)
        task_enc = {
            'train': [{
                'input': geom_enc([[colmapper[sym] for sym in row] for row in task['train'][ex_idx]['input']]),
                'output': geom_enc([[colmapper[sym] for sym in row] for row in task['train'][ex_idx]['output']]),
            } for ex_idx in demo_indices],
            'test': [{'input': geom_enc([[colmapper[sym] for sym in row] for row in task['test'][0]['input']])}]
        }
        tasks_auged_arr.append(task_enc)
        dec_arr.append(dec)
    return tasks_auged_arr, dec_arr

### CODE CELL ###
def make_datasets(train_data, keys, num_ttt_augs, num_infer_augs, replace_infer_dataset, is_large=False, tokenizer=None):
    infer_dataset = dict()
    ttt_dataset = []
    pbar = tqdm.tqdm(enumerate(keys))
    for idx, key in pbar:
        infer_task_augms, infer_decs = get_n_augs(train_data[key], num_infer_augs)
        if is_large:
            a = []
            b = []
            for x, y in zip(infer_task_augms, infer_decs):
                if len(tokenizer.encode(makeprompt(x))) < 1900:
                    a.append(x)
                    b.append(y)
            infer_dataset[key] = {'tasks': a, 'decs': b}
        else:
            infer_dataset[key] = {'tasks': infer_task_augms, 'decs': infer_decs}
        if replace_infer_dataset:
            ttt_task_augms = get_n_augs(train_data[key], num_ttt_augs)[0]
        else:
            ttt_task_augms = infer_task_augms[:num_infer_augs]
        for task_enc in ttt_task_augms:
            train_examples = task_enc['train']
            i = randint(0, len(train_examples)-1)
            train_task = {
                'train': train_examples[:i] + train_examples[i+1:],
                'test': [{'input': train_examples[i]['input']}]
            }
            prompt = makeprompt(train_task)
            correct_answer = ' ' + output_prefix(task_enc['train'][i]['output']) + grid_to_string(task_enc['train'][i]['output']) + '.'
            is_valid = True
            if is_large:
                inputs_token_count = len(tokenizer.encode(prompt))
                targets_token_count = len(tokenizer.encode(correct_answer))
                if inputs_token_count > 1900 or targets_token_count > 500:
                    is_valid = False
            if is_valid:
                ttt_dataset.append((prompt, correct_answer))
    shuffle(ttt_dataset)
    return ttt_dataset, infer_dataset

### CODE CELL ###
def prep_ttt_dataset(ttt_dataset, test_size):
    shuffle(ttt_dataset)
    dataset = Dataset.from_dict({
        'prompt': [x for x, y in ttt_dataset],
        'correct_answer': [y for x, y in ttt_dataset]
    })
    train_test_split = dataset.train_test_split(test_size=test_size)
    train_dataset = train_test_split['train']
    eval_dataset = train_test_split['test']
    return train_dataset, eval_dataset

### CODE CELL ###
def train(model, tokenizer, train_dataset, eval_dataset, reload_path, train_args, is_large=False):
    def preprocess_function(examples):
        inputs = examples["prompt"]
        targets = examples["correct_answer"]
        model_inputs = tokenizer(inputs, max_length=1900 if is_large else 3000, truncation=True, **([dict(), {'padding': 'max_length'}][is_large]))
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=500 if is_large else 600, truncation=True, **([dict(), {'padding': 'max_length'}][is_large]))
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_eval = eval_dataset.map(preprocess_function, batched=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir='./saved_model',
        evaluation_strategy="epoch",
        fp16=False,
        bf16=False,
        logging_dir='./logs',
        report_to="none",
        save_steps=10e10,
        save_total_limit=0,
        seed=randint(1, 100),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=3,
        **train_args
    )

    if is_large:
        #model.enable_gradient_checkpointing()
        model.gradient_checkpointing_enable()
        model.encoder.gradient_checkpointing = True
        model.decoder.gradient_checkpointing = True

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
    )
    

    try:
        train_result = trainer.train()
    except:
        pass
    tokenizer.save_pretrained(reload_path)
    model.save_pretrained(reload_path)

### CODE CELL ###
def mix_augms(task_augms, decs, expand_factor, prune_factor, force_uniformity=True):
    n = len(task_augms)
    
    indices_options = list(range(len(task_augms)))
    options = []
    for task_idx in indices_options:
        if force_uniformity:
            example_idx = choice(list(range(len(task_augms[task_idx]['train']))))
            options.append((task_idx, example_idx))
        else:
            for example_idx in range(len(task_augms[task_idx]['train'])):
                options.append((task_idx, example_idx))
    num_to_expand = min(int(n * expand_factor), len(options))
    if num_to_expand == 0:
        prune_factor = 0
    selection = sample(options, num_to_expand)
    extra_task_augms = [{
        'train': task_augms[task_idx]['train'][:example_idx] + task_augms[task_idx]['train'][example_idx+1:],
        'test': task_augms[task_idx]['test']
    } for task_idx, example_idx in selection]
    extra_decs = [decs[task_idx] for task_idx, example_idx in selection]
    
    num_to_keep = int(n * (1 - prune_factor))
    if force_uniformity:
        selection_task_indices = [task_idx for task_idx, example_idx in selection]
        select_from_those_tasks = [task_idx for task_idx in indices_options if task_idx not in selection_task_indices]
        if num_to_keep > len(select_from_those_tasks):
            delta = num_to_keep - len(select_from_those_tasks)
            delta_indices = list(sample(selection_task_indices, delta))
            select_from_those_tasks += delta_indices
        selection = sample(select_from_those_tasks, num_to_keep)
    else:
        selection = sample(indices_options, num_to_keep)
    
    pruned_task_augms = [task_augms[idx] for idx in selection]
    pruned_decs = [decs[idx] for idx in selection]
    
    task_augms = pruned_task_augms + extra_task_augms
    decs = pruned_decs + extra_decs
    max_size = min(int(n * (1+expand_factor-prune_factor)), len(task_augms))
    indices = sample(list(range(len(task_augms))), max_size)
    task_augms = [task_augms[idx] for idx in indices]
    decs = [decs[idx] for idx in indices]
    return task_augms, decs

### CODE CELL ###
def predict(model, tokenizer, device, infer_dataset, keys, batch_size, expand_factor, prune_factor, is_large=False):
    pbar = tqdm.tqdm(enumerate(keys))
    preds = dict()
    for idx, key in pbar:
        task_augms, decs = mix_augms(infer_dataset[key]['tasks'], infer_dataset[key]['decs'], expand_factor, prune_factor)
        task_preds = []
        for j in range(len(task_augms)//batch_size+int(len(task_augms)%batch_size)):
            task_augms_batch = task_augms[j*batch_size:(j+1)*batch_size]
            try:
                task_preds.extend(multipredict(model, tokenizer, device, task_augms_batch, is_large=is_large))
            except:
                empty_cache()
                task_preds.extend(multipredict(model, tokenizer, device, task_augms_batch[:len(task_augms_batch)//2], is_large=is_large))
                task_preds.extend(multipredict(model, tokenizer, device, task_augms_batch[len(task_augms_batch)//2:], is_large=is_large))
        task_preds = [dec(pred) for pred, dec in zip(task_preds, decs)]
        preds[key] = task_preds
    return preds

### CODE CELL ###
def cleanfiles():
    folder_path, file_to_keep = "/kaggle/working", "submission.json"
    try:
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"The folder {folder_path} does not exist.")
        file_to_keep_path = os.path.join(folder_path, file_to_keep)
        if not os.path.exists(file_to_keep_path):
            raise FileNotFoundError(f"The file {file_to_keep} does not exist in the folder.")
        abs_file_to_keep = os.path.abspath(file_to_keep_path)
        for root, dirs, files in os.walk(folder_path, topdown=False):
            for name in files:
                file_path = os.path.join(root, name)
                if os.path.abspath(file_path) != abs_file_to_keep:
                    os.remove(file_path)
            for name in dirs:
                dir_path = os.path.join(root, name)
                if not os.path.samefile(dir_path, folder_path):
                    shutil.rmtree(dir_path)

        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):
                shutil.rmtree(item_path)
    except Exception as e:
        pass

### CODE CELL ###
def keysplit(key):
    x = key.split('_')
    return '_'.join(x[:-1]), int(x[-1])

def makesub(full_preds, keys):
    true_keys = list(set([keysplit(k)[0] for k in keys]))
    submission = {k: [] for k in true_keys}
    for key in true_keys:
        tex_keys = sorted([k for k in keys if k.startswith(key)], key=lambda x: keysplit(x))
        for tex_key in tex_keys:
            task_preds = full_preds[tex_key]
            task_preds_unique = [p for i, p in enumerate(task_preds) if task_preds.index(p) == i]
            attempts = sorted(task_preds_unique, key=lambda x: -task_preds.count(x))[:2]
            while len(attempts) < 2:
                attempts.append([[0]])
            submission[key].append({'attempt_1': attempts[0], 'attempt_2': attempts[1]})
    with open('submission.json', 'w') as fp:
        json.dump(submission, fp)
    return submission

### CODE CELL ###
def filter_keys(keys, full_preds, keys_filter_pct):
    filtered = []
    for key in keys:
        if len(full_preds[key]) == 0:
            filtered.append(key)
            continue
        cf = full_preds[key].count
        mxcount = cf(max(full_preds[key], key=cf))
        n = len(full_preds[key])
        if (mxcount / n) < keys_filter_pct:
            filtered.append(key)
    return filtered

def order_keys(keys, full_preds):
    if any(len(full_preds[k]) == 0 for k in keys):
        return keys
    return sorted(
        keys, key=lambda key: full_preds[key].count(max(full_preds[key], key=full_preds[key].count))
    )

### CODE CELL ###
global_num_ttt_augmentations = 1 #240
global_num_infer_augmentations = 20
per_task_num_ttt_augmentations = 0
per_task_num_infer_augmentations = 0

global_max_components = 1
per_task_max_components = 0

replace_infer_dataset = False

batch_size = 7 # non-large 16
buffer = 20 * 60
test_size = 0.01
expand_factor = 0
prune_factor = 0

keys_filter_pct = 0.5

### CODE CELL ###
train_args = {
    "learning_rate": 3e-5,
    "weight_decay": 0.03,
    "num_train_epochs": 1,
    "gradient_accumulation_steps": 16,
}

### CODE CELL ###
model_paths = [
    '/kaggle/input/lt5-arc',
    '/kaggle/input/arc-code-t5',
    '/kaggle/input/arc-lt5-46c-plus-2-encoder-layers-266m',
    '/kaggle/input/2024-10-14-lt5-49c-v1023',
    '/kaggle/input/arc-lt5-base-12-layer-45-5',
]
model_paths = [
    '/kaggle/input/codet5-large'
]
data_path = '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json' # for submission
data_path = '/kaggle/input/arc-prize-2025/arc-agi_evaluation_challenges.json' # for test

### CODE CELL ###
train_data = get_data(data_path)
keys = list(train_data.keys())
all_keys = [key for key in keys]

### CODE CELL ###
full_preds = {k: [] for k in keys}
reload_path = 'model_fine_tuned'

### CODE CELL ###
# global finetuning
expected_runtime = 0
elapsed_time = time.time() - start_time
component_count = 0
while (
    (elapsed_time + expected_runtime + buffer) < total_time
) and (
    component_count < global_max_components
):
    component_start = time.time()
    model_path = model_paths[component_count%len(model_paths)]
    is_large = model_path == '/kaggle/input/codet5-large'
    model, tokenizer, device = get_model(model_path)
    ttt_dataset, infer_dataset = make_datasets(train_data, keys, global_num_ttt_augmentations//2 if is_large else global_num_ttt_augmentations, global_num_infer_augmentations//2 if is_large else global_num_infer_augmentations, replace_infer_dataset, is_large, tokenizer)
    train_dataset, eval_dataset = prep_ttt_dataset(ttt_dataset, test_size)
    train(model, tokenizer, train_dataset, eval_dataset, reload_path, train_args, is_large)
    model, tokenizer, device = get_model(reload_path)
    preds = predict(model, tokenizer, device, infer_dataset, keys, batch_size, expand_factor, prune_factor, is_large)
    empty_cache()
    for key, task_preds in preds.items():
        full_preds[key].extend(task_preds)
    submission = makesub(full_preds, all_keys)
    cleanfiles()
    keys = filter_keys(keys, full_preds, keys_filter_pct)
    component_count += 1
    component_end = time.time()
    component_duration = component_end - component_start
    expected_runtime = max(expected_runtime, component_duration)
    elapsed_time = time.time() - start_time

### CODE CELL ###
# per-task finetuning
component_count = 0
while component_count < per_task_max_components:
    #model_path = model_paths[component_count%len(model_paths)]
    model_path = model_paths[(component_count+1)%len(model_paths)]
    is_large = model_path == '/kaggle/input/arc-code-t5'
    for key in order_keys(keys, full_preds):
        model, tokenizer, device = get_model(model_path)
        #ttt_dataset, infer_dataset = make_datasets(train_data, [key], per_task_num_ttt_augmentations, per_task_num_infer_augmentations, replace_infer_dataset, is_large, tokenizer)
        ttt_dataset, infer_dataset = make_datasets(train_data, [key], per_task_num_ttt_augmentations//2 if is_large else per_task_num_ttt_augmentations, per_task_num_infer_augmentations//2 if is_large else per_task_num_infer_augmentations, replace_infer_dataset, is_large, tokenizer)
        train_dataset, eval_dataset = prep_ttt_dataset(ttt_dataset, test_size)
        train(model, tokenizer, train_dataset, eval_dataset, reload_path, train_args, is_large)
        model, tokenizer, device = get_model(reload_path)
        preds = predict(model, tokenizer, device, infer_dataset, [key], batch_size, expand_factor, prune_factor, is_large)
        empty_cache()
        full_preds[key].extend(preds[key])
        submission = makesub(full_preds, all_keys)
        cleanfiles()
        if (time.time() - start_time + buffer) > total_time:
            break
    if (time.time() - start_time + buffer) > total_time:
        break
    keys = filter_keys(keys, full_preds, keys_filter_pct)
    component_count += 1
