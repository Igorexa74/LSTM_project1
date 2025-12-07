import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


# класс датасета
class NextTokenDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.samples = []

        for line in texts:
            token_ids = tokenizer.encode(line, is_split_into_words=True, add_special_tokens=True, return_tensors='pt')
            
            context = token_ids[0][:-1] 
            target = token_ids[0][-1:]

            self.samples.append((context, target))

           
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return {
            'context': x, 
            'target': y
        }


def collate_fn(batch): 
    # список текстов и классов из батча
    contexts = [item['context'] for item in batch]
    targets = torch.stack([item['target'] for item in batch])

    # дополняем тексты в батче padding'ом
    padded_contexts = pad_sequence(contexts, batch_first=True, padding_value=0)

    # lengths = [len(text) for text in texts]
    lengths = torch.tensor([len(text) for text in contexts])
    # считаем маски
    masks = (padded_contexts != 0).long()

    # возвращаем преобразованный батч
    return {
        'texts': padded_contexts,
        'masks': masks,
        'lengths': lengths,
        'targets': targets
    }


