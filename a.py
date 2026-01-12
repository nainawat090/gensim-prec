import numpy as np 
import pandas as pd 

import gensim 
import os 

from nltk import sent_tokenize 
from gensim.utils import simple_preprocess 
import nltk
nltk.download('punkt_tab')

story = []
for filename in os.listdir("C:\\Users\\soura\\OneDrive\\Desktop\\nlp-gensim\\data"):
    f = open(os.path.join("C:\\Users\\soura\\OneDrive\\Desktop\\nlp-gensim\\data" , filename)) 
    corpus = f.read() 
    raw_sent = sent_tokenize(corpus) 
    for sent in raw_sent :
        story.append(simple_preprocess(sent)) 
        

print(len(story)) 

### story 
model = gensim.models.Word2Vec(
    window = 10 ,
    min_count = 2
)

model.build_vocab(story) 

print(model.train(story, total_examples = model.corpus_count , epochs = model.epochs)) 

# print(model.wv.most_similar('daenerys'))

print(model.wv.doesnt_match(['jon' , 'rikon' , 'arya' , 'sansa' , 'bran']) )


# model.wv.doesnt_match(['cersei' , 'jaime' , 'bronn' , 'tyrion']) 

# print(model.wv['jon']) 