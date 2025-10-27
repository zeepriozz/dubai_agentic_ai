from transformers import TFAutoModelForSeq2SeqLM, AutoTokenizer
from .utils import HF_LLM_MODEL
import tensorflow as tf

print('Loading TensorFlow LLM model from Hugging Face (may download weights)...')
tokenizer = AutoTokenizer.from_pretrained(HF_LLM_MODEL)
model = TFAutoModelForSeq2SeqLM.from_pretrained(HF_LLM_MODEL, from_pt=False)

def generate(prompt, max_length=200):
    inputs = tokenizer(prompt, return_tensors='tf')
    out = model.generate(**inputs, max_length=max_length)
    text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
    return text