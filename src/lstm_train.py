import torch
from torch.utils.data import DataLoader
import pandas as pd
from transformers import AutoTokenizer
from next_token_dataset import NextTokenDataset, collate_fn
from tqdm import tqdm
from lstm_model import NextTokenGenerationModel
import torch.nn as nn


MODEL_NAME = 'distilgpt2'
BATCH_SIZE = 64

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, add_prefix_space=True)


# загружаем ранее подготовленные данные
train_texts = pd.read_csv('data/train.csv', header=None, nrows=100)
val_texts = pd.read_csv('data/val.csv', header=None, nrows=100)

train_dataset = NextTokenDataset(train_texts.values.tolist(), tokenizer)
val_dataset = NextTokenDataset(val_texts.values.tolist(), tokenizer)

# даталоадеры
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)


model = NextTokenGenerationModel(tokenizer.vocab_size, combine="concat")
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
criterion = nn.CrossEntropyLoss()


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    sum_loss = 0
    with torch.no_grad():
        for batch in loader:
            x_batch, y_batch, lengths = batch['texts'], batch['targets'], batch['lengths']
            x_batch, y_batch, lengths = batch['texts'], batch['targets'], batch['lengths']

        
            output = model(x_batch, lengths)

            logits = output.reshape(-1, output.size(-1))  
            targets = y_batch.reshape(-1)   

            loss = criterion(logits, targets)
            sum_loss += loss.item()

            preds = torch.argmax(output, dim=1) 
            accuracy += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    return sum_loss / total, accuracy / total


# Основной цикл обучения
n_epochs = 3

for epoch in range(n_epochs):
    model.train()
    train_loss = 0.
    for batch in tqdm(train_dataloader):

        x_batch, y_batch, lengths = batch['texts'], batch['targets'], batch['lengths']
        optimizer.zero_grad()
     
        output = model(x_batch, lengths)

        
        logits = output.reshape(-1, output.size(-1))  
        targets = y_batch.reshape(-1)   

        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()
        train_loss += loss.item()


    # train_loss /= len(train_dataloader)
    # print('train_loss: ', train_loss)
    # val_loss, val_acc = evaluate(model, val_dataloader)
    # print(f"Epoch {epoch+1} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f} | Val Accuracy: {val_acc:.2%}")





