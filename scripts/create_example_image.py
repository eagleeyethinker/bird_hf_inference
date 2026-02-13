from PIL import Image
import os
p='data/test/0'
os.makedirs(p, exist_ok=True)
img=Image.new('RGB',(224,224),(128,200,150))
img.save(os.path.join(p,'example.jpg'))
print('Wrote',os.path.join(p,'example.jpg'))
