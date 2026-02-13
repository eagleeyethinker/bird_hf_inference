import os

p='data/train'
folders = [d for d in os.listdir(p) if os.path.isdir(os.path.join(p,d))]
# sort by integer value when possible
try:
    folders_sorted = sorted(folders, key=lambda x: int(x))
except Exception:
    folders_sorted = sorted(folders)

with open('labels.txt','w',encoding='utf-8') as f:
    for name in folders_sorted:
        f.write(name + '\n')

print('Wrote labels.txt with', len(folders_sorted), 'entries')
