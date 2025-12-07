import re
import pandas as pd
from sklearn.model_selection import train_test_split

def clean_string(text):
    # приведение к нижнему регистру
    text = text.lower()

    # удаление ссылок
    text = re.sub(r'https?://\S+', '', text)

    # удаление упоминаний
    text = re.sub(r'@\S+', '', text)

    # удаление всего, кроме латинских букв, цифр и пробелов
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # удаление дублирующихся пробелов, удаление пробелов по краям
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


df = pd.read_csv('data/raw_dataset.csv', header=None, encoding='latin-1')

print('clear')
df[5] = df[5].apply(lambda tweet: clean_string(tweet))

print('filterd')
# удаляем слишком короткие тексты
df = df[df[5].str.split().str.len() > 5]

df.to_csv('data/clean_dataset.csv', index=False)

print('split')
train_texts, tmp = train_test_split(df[5], train_size=0.8, random_state=42)
val_texts, test_text = train_test_split(tmp, train_size=0.5, random_state=42)

train_texts.to_csv('data/train.csv', header=False, index=False)
val_texts.to_csv('data/val.csv', header=False, index=False)
test_text.to_csv('data/test.csv', header=False, index=False)

print("train texts len: ", len(train_texts))
print("validation texts len: ", len(val_texts))
print("test texts len: ", len(test_text))


