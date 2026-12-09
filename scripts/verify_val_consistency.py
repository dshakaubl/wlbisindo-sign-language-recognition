import pandas as pd
import numpy as np
from pathlib import Path

splits = ['A', 'B1', 'B2', 'B3', 'B4', 'B5']
repo = Path('.')

print('=== 1. JUMLAH BARIS data/csv_ssf/{spoter,siformer}/{split}_val.csv ===')
for sp in splits:
    sp_csv = repo / f'data/csv_ssf/spoter/{sp}_val.csv'
    sf_csv = repo / f'data/csv_ssf/siformer/{sp}_val.csv'
    n_sp = len(pd.read_csv(sp_csv))
    n_sf = len(pd.read_csv(sf_csv))
    print(f'Split {sp}: SPOTER val = {n_sp} baris | SiFormer val = {n_sf} baris')

print('\n=== 2. SHAPE ARRAY VAL DI PROBS LAMA (ENSEMBLE V3) ===')
for sp in splits:
    sp_p = repo / f'results/probs/{sp}_spoter_s0/val.npz'
    sf_p = repo / f'results/probs/{sp}_siformer_s0/val.npz'
    mv_p = repo / f'results/probs/{sp}_mvit_s0/val.npz'
    
    d_sp = np.load(sp_p, allow_pickle=True)
    d_sf = np.load(sf_p, allow_pickle=True)
    d_mv = np.load(mv_p, allow_pickle=True)
    
    print(f'Split {sp}: SPOTER probs={d_sp["probs"].shape}, vids={len(d_sp["video_id"])} | SiFormer probs={d_sf["probs"].shape} | MViTv2 probs={d_mv["probs"].shape}, vids={len(d_mv["video_id"])}')

print('\n=== 3. KONSISTENSI VIDEO_ID DAN URUTAN (CSV SSF vs PROBS LAMA) ===')
all_match = True
for sp in splits:
    csv_vids = pd.read_csv(repo / f'data/csv_ssf/spoter/{sp}_val.csv')['video_id'].astype(str).tolist()
    d_sp = np.load(repo / f'results/probs/{sp}_spoter_s0/val.npz', allow_pickle=True)
    d_mv = np.load(repo / f'results/probs/{sp}_mvit_s0/val.npz', allow_pickle=True)
    
    sp_vids = d_sp['video_id'].astype(str).tolist()
    mv_vids = d_mv['video_id'].astype(str).tolist()
    
    match_sp = (csv_vids == sp_vids)
    match_mv = (csv_vids == mv_vids)
    if not (match_sp and match_mv):
        all_match = False
    print(f'Split {sp}: CSV SSF == SPOTER val.npz: {match_sp} | CSV SSF == MViTv2 val.npz: {match_mv}')

print(f'\nHASIL KESELURUHAN COCOK: {all_match}')
