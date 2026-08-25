import conllu
from conllu.models import TokenList, Token
import pandas as pd
import pandas as pd
from conllu import parse_incr
import torch
import torchaudio
import hashlib
import sys
sys.path.append('./')
from utils.forced_alignment import *
from utils.conllu_parse import *
from utils.conllu_samecase_punct import *

from pathlib import Path
import time
import os


dict_audiofiles = dict()
repetition_audio = []
transcription_placeholder=[]


def tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


def same_audio(csv_file):
    df = pd.read_csv(csv_file)

    audio_files_id = dict(zip(df['ID'].to_list(), df['wav'].to_list()))

    global dict_audiofiles
    global repetition_audio

    for ID in list(audio_files_id.keys()):
        file = audio_files_id[ID]
        audio_tensor = torchaudio.load(file)
        audio_hash = tensor_hash(audio_tensor[0][0])

        if audio_hash in dict_audiofiles:
            repetition_audio.append([ID, dict_audiofiles[audio_hash]])
        else:
            dict_audiofiles[audio_hash] = ID


def placeholder(csv_file):
    global transcription_placeholder
    df = pd.read_csv(csv_file)
    transcription_id = dict(zip(df['ID'].to_list(), df['wrd'].to_list()))

    for ID in list(transcription_id.keys()):
        transcription = transcription_id[ID]
        if transcription.find("name:")>=0:
            transcription_placeholder.append(ID)

forcedalignment = ForcedAlignment()
def alignment(df):
    global path_fa
    url=df['wav']
    transcript=df['wrd']
    ID=df['ID']

    audio_fa_path=f'{path_fa}/{ID}.wav'

    audio_fa_path,score,duration_fa=forcedalignment.forward(url, transcript, audio_fa_path)
    df['audio_fa_path']=audio_fa_path
    df['fa_score']=score
    df['duration_fa']=duration_fa
    return df

def selected_ids_conllu_in_order(input_file, output_file, id_to_include):
    with  open(output_file, "w", encoding="utf-8") as outfile:
        for id_ in id_to_include:
            with open(input_file, "r", encoding="utf-8") as infile:
                for i, tokenlist in enumerate(conllu.parse_incr(infile)):
                    if tokenlist.metadata['sent_id'] == id_:
                        outfile.write(tokenlist.serialize())


def check_required_files(required_files):
    """
    Check if all required files exist in the current directory.
    """
    missing_files = [f for f in required_files if not os.path.isfile(f)]

    if missing_files:
        print("Error: The following conllu files are missing in the current directory. Download them from Universal dependencies")
        for file in missing_files:
            print(f" - {file}")

        print("\nTerminating the program.", flush=True)
        sys.exit(1)

    print("All conllu files are present.", flush=True)
    return True

if __name__=='__main__':

    print(
        'This code removes noise (as described in the paper) from slovenian data. Additionally, in the paper, observations with ASR model Word Error rate>50% were also removed')

    print('This code needs slovenian conllu files (train, test, dev) in the current directory as named in required_files. It outputs the final csv files for train, test and dev')
    print('It takes around 2 hours on A100 GPU')

    required_files = ["sl_sst-ud-train.conllu", "sl_sst-ud-test.conllu", "sl_sst-ud-dev.conllu" ]


    check_required_files(required_files)
    print('Starting to edit conllu files', flush=True)

    # Check files before continuing


    for mode in ['train', 'dev', 'test']:
        input_file = f"sl_sst-ud-{mode}.conllu"
        input_train_path = Path('./.')
        samecase_file = f"sl_sst-ud-{mode}_samecase.conllu"
        wo_punct_file = f"sl_sst-ud-{mode}_samecase_wo_punct.conllu"
        conllu_modify = Conllu_modify()
        conllu_modify.conllu_same_case_l(input_file, samecase_file)
        conllu_modify.conllu_rm_punct(samecase_file, wo_punct_file)
        os.system(f"rm {samecase_file}")
    print('Conllu files editing done', flush=True)


    print('Creating csv files')
    cwd = os.getcwd()
    cwd = Path(cwd)
    file_parent = cwd
    input_audio_path = file_parent / 'audio'
    input_audio_path.mkdir(parents=True, exist_ok=True)

    for mode in ['train', 'dev', 'test']:
        file_name=f"sl_sst-ud-{mode}_samecase_wo_punct.conllu"
        conllu_parse = Conllu_parse(input_audio_path)
        df = conllu_parse.parse(file_name)
        df = conllu_parse.add_mp3_segment()


        df_csv = df.copy()

        # df_csv['ID'] = df_csv['wav'].apply(lambda x: Path(x).stem)
        # df_csv['duration'] = (df_csv['speech_end'].apply(lambda x: int(x)) - df_csv['speech_start'].apply(   lambda x: int(x))) / 1000
        # df_csv = df_csv.loc[df_csv['duration'] <= 0]
        df_csv.reset_index(drop=True, inplace=True)
        df_csv = df_csv.loc[:, ['ID', 'duration', 'wav', 'wrd', 'pos', 'gov', 'dep', 'sound_url']]  # 'duration',
        df_csv.to_csv(file_parent / f'{mode}.csv', index=False)

    print('CSV files done', flush=True)
    print('Removing Noise', flush=True)

    for mode in ['train', 'dev', 'test']:
        same_audio(f'{mode}.csv')
        placeholder(f'{mode}.csv')

    IDs_remove=[]
    IDs_remove.extend(repetition_audio)
    IDs_remove.extend(transcription_placeholder)



    for mode in ['train', 'dev', 'test']:
        df=pd.read_csv(f'{mode}.csv')
        print(f'len before removing noise {mode}:  {len(df)}', flush=True)
        df = df[~df['ID'].isin(IDs_remove)]
        df.to_csv(f'{mode}_upd.csv', index=False)
        print(f'len after removing noise {mode}:  {len(df)}', flush=True)


    path_fa = file_parent / 'audio' / 'forcedalignment'
    path_fa.mkdir(parents=True, exist_ok=True)

    print(f'Starting FA', flush=True)
    
    for mode in ['train', 'dev', 'test']:
        df = pd.read_csv(f'{mode}_upd.csv')
        s = time.time()
        df = df.apply(alignment, axis=1)
        e = time.time()
        print(f'Time taken in FA for {mode} mode is {(e - s)/60} mins', flush=True)
        rename_col = ({'duration': 'duration_old', 'wav': 'wav_old', 'audio_fa_path': 'wav', 'duration_fa': 'duration'})
        df.rename(rename_col, axis=1, inplace=True)
        df.to_csv(f'{mode}_f.csv', index=False)

    print(f'Done FA', flush=True)

    for mode in ['train', 'dev', 'test']:
        df = pd.read_csv(f'{mode}_f.csv')
        IDs=df['ID'].to_list()
        input_conllu=f"sl_sst-ud-{mode}_samecase_wo_punct.conllu"
        output_conllu=f"sl_sst-ud-{mode}_f.conllu"
        selected_ids_conllu_in_order(input_conllu, output_conllu, IDs)

    for mode in ['train', 'dev', 'test']:
        os.system(f"rm {mode}_upd.csv")
        os.system(f"rm {mode}.csv")
        os.system(f"rm sl_sst-ud-{mode}_samecase_wo_punct.conllu")

    print('The code has run successfully', flush=True)
