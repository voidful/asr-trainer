# one script for xls-r/xlsr/whisper fine-tuning

script modify from https://huggingface.co/blog/fine-tune-xlsr-wav2vec2

- fix large memory usage during eval metric calculation
- add cer and wer for evaluation

[Dependencies](requirements.txt) · [Tests](tests) · [Training script](train.py) · [Evaluation](eval.ipynb)

## install requirement

`pip install -r requirements.txt`

## Common Voice (requires access to a compatible hosted dataset)

Replace `COMMON_VOICE_DATASET` with a dataset identifier available to your account.
```
python -m torch.distributed.launch --nproc_per_node=2 \
train.py \
--train_set COMMON_VOICE_DATASET \
--train_subset zh-TW \
--train_split train \
--test_split validation \
--tokenize_config voidful/wav2vec2-large-xlsr-53-tw-gpt \
--model_config facebook/wav2vec2-xls-r-300m \
--batch 10 \
--group_by_length \
--max_input_length_in_sec 20
```

```
python -m torch.distributed.launch --nproc_per_node=2 \
train.py \
--train_set COMMON_VOICE_DATASET \
--train_subset zh-TW \
--train_split train --test_split validation \
--model_config openai/whisper-base \
--batch 10 \
--group_by_length \
--max_input_length_in_sec 20
```

## Check a local recording before training

Save this as `data.csv` in UTF-8. Replace the sample path with your own
recording. Relative paths start at the CSV directory. Existing paths
relative to the working directory are also accepted.

```csv
path,text
audio/001.wav,"這是第一句, 接著是第二句"
```

```bash
python -m pip install numpy scipy soundfile
python train.py --check_data --custom_set_train data.csv
```

This reads the audio without downloading weights or starting a trainer. One
recording gives a preview with `train=1 test=0`. The loader also accepts
`path,sentence`. It mixes channels to mono and resamples to 16 kHz.
With `--max_input_length_in_sec 15`, only recordings strictly between 1
and 15 seconds are kept.
The preview lists excluded recordings with their CSV line, filename and
duration on stderr. It also warns if every sample after mono conversion
is zero. Silence alone does not discard a recording. Check the transcript
and listen to the clip before using it for training.

### Fine-tune on local recordings

Install the full requirements and prepare a separate `dev.csv` with different
recordings and the same header. Verify both splits before training.

```bash
python train.py --check_data --custom_set_train data.csv --custom_set_test dev.csv
python train.py --custom_set_train data.csv --custom_set_test dev.csv \
  --tokenize_config voidful/wav2vec2-large-xlsr-53-tw-gpt \
  --model_config facebook/wav2vec2-xls-r-300m \
  --batch 3 --grad_accum 15 --epoch 1 --num_proc 1
```

For Whisper, replace the model and tokenizer lines with
`--model_config openai/whisper-base`. For multiple GPUs, replace
`python train.py` with `torchrun --nproc_per_node=2 train.py`.

When `--custom_set_test` is omitted, training needs at least two unique
recording paths and holds out 10% of paths (rounded up, seed 42).
Repeated paths stay together. Check for duplicated audio under other
filenames and split speakers separately. Evaluation defaults to each
epoch. Use `--eval_steps 100` for step-based evaluation and saving.
Local CSV training disables external reporting by default. To enable a
Trainer integration, specify `--report_to` explicitly. Training writes
features, labels and predictions to disk. Keep these outputs private.

## Example with a hosted dataset

```shell
python -m torch.distributed.launch --nproc_per_node=2 \
train.py --tokenize_config facebook/hubert-large-ls960-ft \
--model_config ntu-spml/distilhubert \
--group_by_length \
--train_set librispeech_asr \
--train_subset all \
--train_split train.clean.100+train.clean.360+train.other.500 \
--test_split test.other \
--learning_rate 0.0003 \
--batch 30 \
--logging_steps 10 \
--eval_steps 60 \
--epoch 150 \
--use_auth_token \
--output_dir ./model_sweep \
--overwrite_output_dir
```

Train whisper on custom dataset
```shell
python train.py --tokenize_config openai/whisper-base \
--model_config openai/whisper-base \
--group_by_length \
--custom_set_train cm_train_unified.csv \
--custom_set_test cm_dev_unified.csv \
--output_dir ./whisper-custom \
--overwrite_output_dir
```

## sweep usage

`python -m wandb sweep ./sweep_xxx.yaml`   
`python -m wandb agent xxxxxxxxxxxxxx`

### test command

python train.py --tokenize_config facebook/hubert-large-ls960-ft --model_config ntu-spml/distilhubert --group_by_length --train_set hf-internal-testing/librispeech_asr_dummy --train_split validation --train_subset clean --test_split validation --test_subset clean --learning_rate 0.0003 --batch 30 --logging_steps 10 --eval_steps 60 --epoch 150 --use_auth_token --output_dir ./model_test --overwrite_output_dir --batch 3

python train.py --tokenize_config openai/whisper-tiny --model_config openai/whisper-tiny --group_by_length --train_set hf-internal-testing/librispeech_asr_dummy --train_split validation --train_subset clean --test_split validation --test_subset clean --learning_rate 0.0003 --batch 30 --logging_steps 10 --eval_steps 60 --epoch 150 --use_auth_token --output_dir ./model_test --overwrite_output_dir --batch 3

