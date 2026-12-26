from dataclasses import dataclass
from typing import Dict, List, Union, Any

import torch
from .local_audio import RATE, load_audio
from transformers import Wav2Vec2Processor


def encode_dataset(batch, processor, phonemize=False, backend=None, separator=None):
    if not isinstance(batch["labels"], list):
        if phonemize:
            with processor.as_target_processor():
                if phonemize == 'g2p':
                    batch["labels"] = processor(backend.encode(batch["labels"])).input_ids
                else:
                    batch["labels"] = processor(backend.phonemize([batch["labels"]], separator=separator)[0]).input_ids
        else:
            try:
                with processor.as_target_processor():
                    line = bytes(batch["labels"], 'utf-8').decode('utf-8', 'ignore')
                    batch["labels"] = processor(line).input_ids
            except Exception as e:
                line = bytes(batch["labels"], 'utf-8').decode('utf-8', 'ignore')
                batch["labels"] = processor.tokenizer(line).input_ids
    return batch


def prepare_dataset_hf(batch, processor, audio_feature_key):
    audio = batch["audio"]
    batch[audio_feature_key] = processor(audio["array"], sampling_rate=audio["sampling_rate"]).get(audio_feature_key)[0]
    batch["lengths"] = len(audio["array"])
    if 'sentence' in batch:
        batch["labels"] = batch["sentence"]
    else:
        batch["labels"] = batch["text"]
    return batch


def prepare_dataset_custom(batch, audio_feature_key, feature_extractor=None):
    samples = load_audio(batch["path"])
    batch["lengths"] = len(samples)
    if feature_extractor is None:
        if audio_feature_key != "input_values":
            raise ValueError("A feature extractor is required for " + audio_feature_key)
        batch[audio_feature_key] = samples
    else:
        processed = feature_extractor(samples, sampling_rate=RATE)
        batch[audio_feature_key] = processed[audio_feature_key][0]
    batch["labels"] = batch["sentence"] if "sentence" in batch else batch["text"]
    return batch


def prepare_dataset_whisper(batch, feature_extractor, audio_feature_key):
    return prepare_dataset_custom(batch, audio_feature_key, feature_extractor)


@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    audio_feature_key: str = "input_values"

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different length and need
        # different padding methods
        input_values = [{self.audio_feature_key: feature[self.audio_feature_key]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(
            input_values,
            padding=self.padding,
            return_tensors="pt",
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, padding=self.padding, return_tensors="pt"
        )

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        batch["labels"] = labels
        return batch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    audio_feature_key: str = "input_features"

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [{self.audio_feature_key: feature[self.audio_feature_key]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch
