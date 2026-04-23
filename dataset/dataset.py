from distutils.command.config import config
import json
import os
import random

from torch.utils.data import Dataset
import torch
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

from dataset.utils import pre_caption
import os
from torchvision.transforms.functional import hflip, resize

import math
import random
from random import random as rand

class DGM4_Dataset(Dataset):
    def __init__(self, config, ann_file, transform, max_words=30, is_train=True): 
        dataset_candidates = [
            os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets')),
            os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'datasets')),
            os.path.abspath('../../datasets')
        ]
        self.root_dir = next((path for path in dataset_candidates if os.path.exists(path)), dataset_candidates[0])
        self.ann = []
        for f in ann_file:
            self.ann += json.load(open(f,'r'))
        if 'dataset_division' in config:
            self.ann = self.ann[:int(len(self.ann)/config['dataset_division'])]

        self.transform = transform
        self.max_words = max_words
        self.image_res = config['image_res']

        self.is_train = is_train
        
    def __len__(self):
        return len(self.ann)

    def get_bbox(self, bbox):
        xmin, ymin, xmax, ymax = bbox
        w = xmax - xmin
        h = ymax - ymin
        return int(xmin), int(ymin), int(w), int(h)    

    def __getitem__(self, index):    
        
        for _ in range(20):
            ann = self.ann[index]
            img_dir = ann['image']    
            image_dir_all = f'{self.root_dir}/{img_dir}'

            try:
                image = Image.open(image_dir_all).convert('RGB')
                break
            except Exception:
                # Use a dummy image if loading fails
                dummy_path = 'figs/dataset.jpg'
                if os.path.exists(dummy_path):
                    image = Image.open(dummy_path).convert('RGB')
                    break
                index = random.randint(0, len(self.ann) - 1)
        else:
            raise ValueError('Failed to load a valid image after multiple retries')
                         
        W, H = image.size
        has_bbox = False
        try:
            x, y, w, h = self.get_bbox(ann['fake_image_box'])
            has_bbox = True
        except:
            fake_image_box = torch.tensor([0, 0, 0, 0], dtype=torch.float)

        do_hflip = False
        if self.is_train:
            if rand() < 0.5:
                # flipped applied
                image = hflip(image)
                do_hflip = True

            image = resize(image, [self.image_res, self.image_res], interpolation=Image.BICUBIC)
        image = self.transform(image)
            
        if has_bbox:
            # flipped applied
            if do_hflip:  
                x = (W - x) - w  # W is w0

            # resize applied
            x = self.image_res / W * x
            w = self.image_res / W * w
            y = self.image_res / H * y
            h = self.image_res / H * h

            center_x = x + 1 / 2 * w
            center_y = y + 1 / 2 * h

            fake_image_box = torch.tensor([center_x / self.image_res, 
                        center_y / self.image_res,
                        w / self.image_res, 
                        h / self.image_res],
                        dtype=torch.float)

        label = ann['fake_cls']
        caption = pre_caption(ann['text'], self.max_words)
        fake_text_pos = ann['fake_text_pos']

        fake_text_pos_list = torch.zeros(self.max_words)

        for i in fake_text_pos:
            if i<self.max_words:
                fake_text_pos_list[i]=1
        
                
        return image, label, caption, fake_image_box, fake_text_pos_list, W, H
