from datasets import load_dataset

print('Fetching dataset labels from HF...')
d = load_dataset('yashikota/birds-525-species-image-classification')
names = d['train'].features['label'].names
with open('labels_hf.txt','w',encoding='utf-8') as f:
    f.write('\n'.join(names))
print('Wrote labels_hf.txt with', len(names), 'entries')
