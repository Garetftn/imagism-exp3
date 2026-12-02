# %%
analysis_basis = "sentences"
import numpy as np
import json
import os

from datasets import load_dataset

import pandas as pd

def save_love():
    with open('data/some_imagists.json', 'r') as f:
        imagists = json.load(f)

    poets = imagists.keys()
    #print(poets)
    # %%
    # and we get the poetry from:
    # https://huggingface.co/datasets/merve/poetry
    "fetching love_orig from huggingface..."
    ds = load_dataset("merve/poetry")

    # make df
    df = pd.DataFrame(ds['train'])
    print(len(df))
    df.head()


    # # take only the modern


    # %%
    df_modern = df[df['age'] == 'Modern']
    # take only the poems where type is Love
    df_love = df_modern[df_modern['type'] == 'Love']
    print('len df', len(df_love))
    # remove any others that are in the imagist poets
    df_love = df_love[~df_love['author'].isin(poets)]
    print('len df after filtering authors', len(df_love))


    def clean_poem(text):
        out = []
        for line in text.split('\n'):
            line = line.replace('\r', '').replace('*', '').replace('  ', ' ').strip()
            low = line.lower()
            if len(line) > 5 and not line.isdigit() and 'copyright' not in low and 'reprint' not in low:
                out.append(line)
        return '\n'.join(out)

    cleaned = df_love['content'].apply(clean_poem).tolist()
    df_love['content'] = cleaned
    out = {}
    for author, group in df_love.groupby("author", sort=False):
        out[author.upper()] = [{"title":t, "poem":p}
                                for t, p in zip(group["poem name"], group["content"])]

    with open("data/modern_love_orig.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)



"""
# exmamine the new clean fuction returns the same lines as origial units_clean_merve:

if True:
    # get all the sentences, seperated by \n
    units = df_love['content'].str.split('\n').explode().tolist()
    # save the author and poem names
    authors = df_love['author'].str.split('\n').explode().tolist()
    print('authors', len(set(authors)))
    poems_names = df_love['poem name'].str.split('\n').explode().tolist()
    #print('poems', len(set(poems)))


    # get the sentences
    units_clean_merve = []
    for line in units:
        # we want to remove extra spaces
        line = line.replace('\n', ' ').replace('  ', ' ')
        line = line.strip().replace('*', '')
        # remove leading and trailing spaces
        line = line.strip()
        units_clean_merve.append(line)
    
    # remove emtpy strings
    units_clean_merve = [unit for unit in units_clean_merve if unit != '']
    # remove sentences that are just a number
    units_clean_merve = [unit for unit in units_clean_merve if not unit.isdigit()]
    # remove empty strings
    units_clean_merve = [unit for unit in units_clean_merve if unit != ' ']
    units_clean_merve = [unit for unit in units_clean_merve if len(unit) > 5]
    # remove \r from strings
    units_clean_merve = [unit.replace('\r', '') for unit in units_clean_merve]
    # remove all sentences containing "copyright"
    units_clean_merve = [unit for unit in units_clean_merve if 'copyright' not in unit.lower()]
    # remove all sentence containing "reprint" or "reprinted"
    units_clean_merve = [unit for unit in units_clean_merve if 'reprint' not in unit.lower()]
    print('no. of lines', len(units_clean_merve))

flat = [l for poem in cleaned for l in poem.split('\n') if l]
print(len(flat), len(units_clean_merve))
print(flat == units_clean_merve)
"""