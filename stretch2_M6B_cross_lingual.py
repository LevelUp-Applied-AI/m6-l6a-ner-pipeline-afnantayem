import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(file_path):
    df = pd.read_csv(file_path)

    return df

def filtered_data(df):
    en_texts = df[df["language"] == "en"]["text"].dropna().tolist()
    ar_texts = df[df["language"] == "ar"]["text"].dropna().tolist()

    en_10 = en_texts[:10]
    ar_10 = ar_texts[:10]

    return en_10, ar_10

def load_multilingual_bert(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    model.eval()
    return tokenizer, model 

def get_embedding(text, tokenizer, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    last_hidden_state = outputs.last_hidden_state

    embedding = torch.mean(last_hidden_state, dim=1)

    return embedding.squeeze().numpy()


if __name__ == "__main__":

    df = load_data("data/climate_articles.csv")
    en_10, ar_10 = filtered_data(df)
    model_name = "bert-base-multilingual-cased"
    tokenizer, model = load_multilingual_bert(model_name)

    en_embeddings = np.array([
        get_embedding(text, tokenizer, model)
        for text in en_10
    ])

    ar_embeddings = np.array([
        get_embedding(text, tokenizer, model)
        for text in ar_10
    ])

    print("English embeddings shape:", en_embeddings.shape)
    print("Arabic embeddings shape:", ar_embeddings.shape)