"""
IMPORTANT!!

The main training process of C4MMD.
You can find the model structure of C4MMD, data processing from ./data/ and the process of training, and all parameter settings.

We did not set the parameters in a form that can be set on the command line. Because that would increase the amount of code.
We hope to help you reproduce our work with minimal code.
"""


import logging
import torch
from torch import nn as nn
import json
from sklearn import metrics
from PIL import Image, ImageFile
from torchvision import transforms
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AutoTokenizer, AdamW, get_linear_schedule_with_warmup
from transformers import ViTFeatureExtractor, ViTModel, XLMRobertaModel
from metaphor_model import MetaphorDetectionModel


import time
import random
import numpy as np
import os
import datetime
from tqdm import tqdm


trained_model_path = f'trained_models/C4MMD.pth'
image_file_path = '/data/lyx/C4MMD-main/data/image'
log_file_name = 'C4MMD'

language_model = '/data/lyx/model/xlm-roberta-base/models--xlm-roberta-base/snapshots/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'
vision_model = '/data/lyx/model/vit-base-patch16-224'
caption_model = '/data/lyx/model/blip-image-captioning-large'

train_data = '/data/lyx/C4MMD-main/data/train_data.json'
val_data = '/data/lyx/C4MMD-main/data/val_data.json'
test_data = '/data/lyx/C4MMD-main/data/test_data.json'
concept_caption_cache = '/data/lyx/C4MMD-main/data/blip_caption_cache.json'

do_train = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ImageFile.LOAD_TRUNCATED_IMAGES = True
NUM_LABELS = 2
LR = 1e-5
EPOCHES = 20
MAX_LEN = 32
seed = 42
BATCH_SIZE = 8
METRIC_AVERAGE = 'weighted'

CROSS_MODAL_INCONGRUITY_CONFIG = {
    "top_k": 5,
    "lambda_shift": 0.6,
    "lambda_cross_shift": 0.35,
    "score_eps": 1e-8,
}

# 鏂板锛屽己鍒跺畾涔夌‘瀹氭€?torch.use_deterministic_algorithms(True)

random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)


def move_to_device(batch, target_device):
    return {key: value.to(target_device) if torch.is_tensor(value) else value for key, value in batch.items()}


def maybe_parallelize(model):
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        logger.info(f"Using DataParallel on {torch.cuda.device_count()} GPUs.")
        return nn.DataParallel(model)
    return model


def model_state_dict(model):
    return model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()


def load_model_state(model, path):
    state_dict = torch.load(path, map_location=device)
    target = model.module if isinstance(model, nn.DataParallel) else model
    target.load_state_dict(state_dict)


def load_caption_cache(path):
    if not path or not os.path.exists(path):
        logger.warning(
            f"Caption cache not found: {path}. The concept branch will use empty captions. "
            f"Run build_concept_caption_cache.py first to enable BLIP image captions."
        )
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class VitBert(nn.Module):
    def __init__(self, vit, bert, num_labels):
        super(VitBert, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(config.hidden_size * 2, self.num_labels)
        self.text_classifier = nn.Linear(config.hidden_size, self.num_labels)
        self.img_classifier = nn.Linear(config.hidden_size * 2, self.num_labels)
        self.bert.config.type_vocab_size = 4
        self.bert.embeddings.token_type_embeddings = nn.Embedding(
            self.bert.config.type_vocab_size, config.hidden_size
        )
        self.bert._init_weights(bert.embeddings.token_type_embeddings)

    def forward(self, text, text_attention, vilt_img, token_type_ids):
        text_hidden_states = self.bert(input_ids=text, attention_mask=text_attention, token_type_ids=token_type_ids)[0]
        outputs = self.vit(pixel_values=vilt_img,)
        hidden_states, pool_output = outputs[0], outputs[1]

        img_features = torch.sum(text_hidden_states * (token_type_ids == 1)[:, :, None], dim=1) / torch.sum(token_type_ids == 1, dim=1)[:, None]
        img_features = torch.cat([pool_output, img_features], dim=-1)

        text_features = torch.sum(text_hidden_states * (token_type_ids == 2)[:, :, None], dim=1) / torch.sum(token_type_ids == 2, dim=1)[:, None]

        hidden_states_mean = torch.sum(text_hidden_states * text_attention[:, :, None], dim=1) / torch.sum(text_attention, dim=1)[:, None]
        mix_fitures = torch.cat([pool_output, hidden_states_mean], dim=-1)

        logits = self.classifier(mix_fitures)
        img_logits = self.img_classifier(img_features)
        text_logits = self.text_classifier(text_features)
        return logits, img_logits, text_logits


class Collator(object):
    def __init__(self, tokenizer, processor, target_size=(512, 512)):
        self.target_size = target_size
        self.tokenizer = tokenizer
        self.processor = processor
        self.device = device

        # Faster-RCNN鐨勯澶勭悊
        self.transform_frcnn = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # ViT鐨勯澶勭悊
        self.vit_extractor = ViTFeatureExtractor.from_pretrained(vision_model)

    def __call__(self, batch):
        max_text_length = max([len(line[0]) for line in batch])
        max_concept_length = max([len(line[6]) for line in batch])
        input_ids, attention_mask = [], []
        concept_input_ids, concept_attention_mask = [], []
        for line in batch:
            inputs, attention = line[0], line[1]
            concept_inputs, concept_attention = line[6], line[7]

            input_ids.append(inputs + [self.tokenizer.pad_token_id] * (max_text_length - len(inputs)))
            attention_mask.append(attention + [0] * (max_text_length - len(attention)))
            concept_input_ids.append(
                concept_inputs + [self.tokenizer.pad_token_id] * (max_concept_length - len(concept_inputs))
            )
            concept_attention_mask.append(concept_attention + [0] * (max_concept_length - len(concept_attention)))

        image_file_path = [line[2] for line in batch]
        lables1, text_lables, img_lables = torch.tensor([line[3] for line in batch]), torch.tensor([line[4] for line in batch]), torch.tensor([line[5] for line in batch])

        # 澶勭悊鍥惧儚锛氬皢璺緞浼犲叆锛岃鍙栧苟杞崲涓洪€傚悎Faster-RCNN鍜孷iT鐨勬牸寮?        
        frcnn_list = []
        vit_list = []

        for img_path in image_file_path:
            img = Image.open(img_path).convert("RGB")  # 鎵撳紑骞惰浆鎹负RGB

            # Faster-RCNN棰勫鐞?            
            image_frcnn = self.transform_frcnn(img)
            frcnn_list.append(image_frcnn)
            image_frcnn_list = torch.stack(frcnn_list).squeeze(1)

            # ViT棰勫鐞?            
            img_encoding = self.vit_extractor(img, padding="max_length", truncation=True, return_tensors='pt')
            vit_list.append(img_encoding['pixel_values'])
            image_vit_list = torch.stack(vit_list).squeeze(1)


        # 杈撳嚭
        outputs = {
            'input_ids': torch.tensor(input_ids),
            'attention_mask': torch.tensor(attention_mask),
            'image_frcnn': image_frcnn_list,  # Faster-RCNN鍥惧儚batch
            'image_vit': image_vit_list,      # ViT鍥惧儚batch
            'concept_input_ids': torch.tensor(concept_input_ids),
            'concept_attention_mask': torch.tensor(concept_attention_mask),
            'lables1': lables1,
            'text_labels': text_lables,
            'img_labels': img_lables,
        }
        return outputs


class VitXLMRDataset(torch.utils.data.Dataset):
    def __init__(self, path, processor, tokenizer, caption_cache=None, usage="train"):
        self.path = path
        self.datas = load_json(path)
        self.processor = processor
        self.tokenizer = tokenizer
        self.caption_cache = caption_cache or {}
        self.usage = usage

    def __len__(self):
        return len(self.datas)

    def convert_str_to_ids(self, discription, head_space=True, max_id_num=100):
        inputs = []
        for i, token in enumerate(discription.split()):
            token = token if i == 0 and not head_space else ' ' + token
            tokenized_token = self.tokenizer(token, add_special_tokens=False)
            inputs += tokenized_token['input_ids']

        inputs = inputs[: max_id_num] if len(inputs) > max_id_num else inputs

        return inputs

    def __getitem__(self, idx):
        line = self.datas[idx]
        img, text, lable, lable2 = line['\ufeffimages_name'], line['text'], int(line['metaphor occurrence']), line['metaphor category']
        text_inputs = self.convert_str_to_ids(text, max_id_num=100)
        text_inputs = [self.tokenizer.cls_token_id] + text_inputs + [self.tokenizer.sep_token_id]

        text_attention = [1] * len(text_inputs)
        caption = line.get("blip_caption") or line.get("qwen3vl_caption") or self.caption_cache.get(img, "")
        concept_text = f"Image caption: {caption}" if caption else "Image caption:"
        concept_inputs = self.convert_str_to_ids(concept_text, max_id_num=96)
        concept_inputs = [self.tokenizer.cls_token_id] + concept_inputs + [self.tokenizer.sep_token_id]
        concept_attention = [1] * len(concept_inputs)
        
        img_path = f'{image_file_path}/{img}'  # 灏嗗浘鍍忚矾寰勪繚瀛樹负img_path

        if lable2 == '' or 'complementary' in lable2:
            img_lable = 0
            text_lable = 0
        elif 'text' in lable2:
            img_lable = 0
            text_lable = 1
        elif 'image' in lable2:
            img_lable = 1
            text_lable = 0
        else:
            raise KeyError

        return text_inputs, text_attention, img_path, lable, text_lable, img_lable, concept_inputs, concept_attention


def format_time(elapsed):
    '''
    Takes a time in seconds and returns a string hh:mm:ss
    '''
    elapsed_rounded = int(round((elapsed)))

    return str(datetime.timedelta(seconds=elapsed_rounded))


def num_correct(preds, labels):
    preds = np.array(preds)
    labels = np.array(labels)
    return np.sum(preds == labels)


def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))


def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def save_best_ACC(f1_log):
    if not os.path.exists('acc_log'):
        os.makedirs('acc_log')

    with open(f'acc_log/{log_file_name}.txt', 'a' if os.path.exists(f'acc_log/{log_file_name}.txt') else 'w') as f:
        json.dump(f1_log, f)
        f.write('\n')


def save_best_F1(f1_log):
    if not os.path.exists('f1_log'):
        os.makedirs('f1_log')

    with open(f'f1_log/{log_file_name}.txt', 'a' if os.path.exists(f'f1_log/{log_file_name}.txt') else 'w') as f:
        json.dump(f1_log, f)
        f.write('\n')


if not os.path.exists('log'):
    os.makedirs('log')
file_handler = logging.FileHandler(f'log/{log_file_name}.txt')
file_handler.setLevel(level=logging.INFO)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

logger.info(f"device:{device}") 

tokenizer = AutoTokenizer.from_pretrained(language_model)
processor = ViTFeatureExtractor.from_pretrained(vision_model)


def train():

    model = MetaphorDetectionModel(
        hidden_dim=768,
        num_classes=2,
        text_encoder_kwargs=CROSS_MODAL_INCONGRUITY_CONFIG,
    )
    caption_cache = load_caption_cache(concept_caption_cache)
    train_dataset = VitXLMRDataset(train_data, processor, tokenizer, caption_cache=caption_cache, usage="train")
    val_dataset = VitXLMRDataset(val_data, processor, tokenizer, caption_cache=caption_cache, usage="val")
    test_dataset = VitXLMRDataset(test_data, processor, tokenizer, caption_cache=caption_cache, usage="test")

    logger.info('{:>5,} training samples'.format(len(train_dataset)))
    logger.info('{:>5,} validation samples'.format(len(val_dataset)))
    logger.info('{:>5,} test samples'.format(len(test_dataset)))
    best_val_f1_score = {'f1': -1,
                         'recall': -1,
                         'precision': -1}

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor),
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    validation_dataloader = DataLoader(
        val_dataset,
        sampler=SequentialSampler(val_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor),
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor),
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    model.to(device)
    model = maybe_parallelize(model)

    optimizer = AdamW(model.parameters(),
                      lr=LR,
                      eps=1e-8
                      )

    total_steps = len(train_dataloader) * EPOCHES

    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=0,
                                                num_training_steps=total_steps)

    loss_func = torch.nn.CrossEntropyLoss()

    total_t0 = time.time()
    best_count = 0
    if do_train:
        for epoch_i in range(0, EPOCHES):
            logger.info("")
            logger.info('======== Epoch {:} / {:} ========'.format(epoch_i + 1, EPOCHES))
            logger.info('Training...')

            t0 = time.time()

            total_train_loss = 0

            model.train()

            for batch in tqdm(train_dataloader, desc="Training"):
                batch = move_to_device(batch, device)
                text = batch['input_ids']
                text_attention = batch['attention_mask']
                image_frcnn = batch['image_frcnn']
                image_vit = batch['image_vit']
                concept_input_ids = batch['concept_input_ids']
                concept_attention_mask = batch['concept_attention_mask']
                labels = batch['lables1']

                # text_lables = batch['text_labels'].to(device)
                # img_lables = batch['img_labels'].to(device)
                # token_type_ids = batch['token_type_ids'].to(device)

                model.zero_grad()

                model_outputs = model(
                    input_ids=text,
                    attention_mask=text_attention,
                    image_frcnn=image_frcnn,
                    image_vit=image_vit,
                    concept_input_ids=concept_input_ids,
                    concept_attention_mask=concept_attention_mask,
                )
                logits, gate = unpack_model_outputs(model_outputs)

                loss = loss_func(logits, labels.long())

                total_loss = loss

                total_train_loss += total_loss.item()
                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

                scheduler.step()

            avg_train_loss = total_train_loss / len(train_dataloader)

            training_time = format_time(time.time() - t0)

            logger.info("")
            logger.info("  Average training loss1: {0:.2f}".format(avg_train_loss))
            logger.info("  Training epcoh took: {:}".format(training_time))

            val_f1_score = evaluation(model, validation_dataloader, epoch_i)
            if best_val_f1_score['f1'] < val_f1_score['f1']:
                best_val_f1_score = val_f1_score
                torch.save(model_state_dict(model), trained_model_path)
                best_count = 0
            else:
                best_count += 1
                if best_count > 10:
                    logger.info("Early Stop!")
                    break

    load_model_state(model, trained_model_path)
    best_test_f1_score = evaluation(model, test_dataloader, 0, val=False, save=True)

    f1_log = {
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'Epoch': EPOCHES,
        'LR': LR,
        'MAX_LEN': MAX_LEN,
        'cross_modal_incongruity_config': CROSS_MODAL_INCONGRUITY_CONFIG,
        'concept_caption_cache': concept_caption_cache,
        'caption_model': caption_model,
        'F1_best_val': best_val_f1_score,
        'F1_best_test': best_test_f1_score,
    }
    save_best_F1(f1_log)
    logger.info("")
    logger.info("Training complete!")
    for key in f1_log:
        logger.info(f'{key}: {f1_log[key]}')
    logger.info("Total training took {:} (h:mm:ss)".format(format_time(time.time() - total_t0)))
    return f1_log


def evaluation(model, dataloader, epoch, val=True, save=False):
    logger.info("")
    logger.info("Running Validation..." if val else "Running Test...")

    t0 = time.time()

    model.eval()

    total_pred = np.array([], dtype=int)
    total_gold = np.array([], dtype=int)

    for batch in tqdm(dataloader, desc="Evaluating" if val else "Testing"):
        batch = move_to_device(batch, device)
        text = batch['input_ids']
        text_attention = batch['attention_mask']
        image_frcnn = batch['image_frcnn']
        image_vit = batch['image_vit']
        concept_input_ids = batch['concept_input_ids']
        concept_attention_mask = batch['concept_attention_mask']
        labels = batch['lables1']



        with torch.no_grad():
            model_outputs = model(
                text,
                text_attention,
                image_frcnn,
                image_vit,
                concept_input_ids=concept_input_ids,
                concept_attention_mask=concept_attention_mask,
            )
            logits, gate = unpack_model_outputs(model_outputs)
            predict = torch.argmax(logits.cpu().detach(), dim=-1)

            total_gold = np.append(total_gold, labels.cpu())
            total_pred = np.append(total_pred, predict)


    if METRIC_AVERAGE not in {'macro', 'weighted'}:
        raise ValueError("METRIC_AVERAGE must be either 'macro' or 'weighted'.")

    acc = round(metrics.accuracy_score(total_gold, total_pred) * 100, 2)
    report = metrics.classification_report(
        total_gold,
        total_pred,
        target_names=['0', '1'],
        digits=4,
        zero_division=0,
    )
    report_dict = metrics.classification_report(
        total_gold,
        total_pred,
        target_names=['0', '1'],
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    confusion = metrics.confusion_matrix(total_gold, total_pred).tolist()
    average_metrics = report_dict[f'{METRIC_AVERAGE} avg']
    f1 = round(average_metrics['f1-score'] * 100, 2)
    recall = round(average_metrics['recall'] * 100, 2)
    precision = round(average_metrics['precision'] * 100, 2)
    record = {
        'epoch': epoch + 1,
        'f1': f1,
        'recall': recall,
        'precision': precision,
        'acc': acc,
        'metric_average': METRIC_AVERAGE,
        'report': report,
        'confusion': confusion,

    }
    logger.info("")
    for key in sorted(record.keys()):
        logger.info(f"  {key} = {str(record[key])}")
    logger.info("")

    if save:
        saved_list = [[int(i), int(j)] for i, j in zip(total_pred, total_gold)]
        save_json('VitXLMR_argument2_test_result.json', saved_list)

    validation_time = format_time(time.time() - t0)

    logger.info("  Validation took: {:}".format(validation_time))

    return record


def unpack_model_outputs(model_outputs):
    if not isinstance(model_outputs, tuple):
        raise TypeError("Model outputs must be a tuple containing at least logits and gate.")

    if len(model_outputs) < 2:
        raise ValueError("Model outputs must contain at least logits and gate.")

    return model_outputs[0], model_outputs[1]


f1_list, recall_list, precision_list, acc_list = [], [], [], []
times = 1

for _ in range(times):
    f1_log = train()
    f1_list.append(f1_log['F1_best_test']['f1'])
    recall_list.append(f1_log['F1_best_test']['recall'])
    precision_list.append(f1_log['F1_best_test']['precision'])
    acc_list.append(f1_log['F1_best_test']['acc'])

logger.info(f'Average F1/Recall/Precision/ACC: {round(sum(f1_list) / times, 2)}/{round(sum(recall_list) / times, 2)}/{round(sum(precision_list) / times, 2)}/{round(sum(acc_list) / times, 2)}')

logger.info(f'end')
