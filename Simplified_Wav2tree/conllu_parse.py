
import conllu
import pydub
from collections import deque
import pandas as pd
import requests
import time
import re
import pydub
from pathlib import Path


class Conllu_parse:
    
    def __init__(self):
        self.df=None
        self.mapping_mp3={}
        pass

    def parse(self, input_file):
        start=time.time()
        
        arr_tokenlist=deque()
        num_records=0

        

        with open(input_file, "r", encoding="utf-8") as data_file:
            for tokenlist in conllu.parse_incr(data_file): 
                #print(tokenlist[0], len(tokenlist))
                arr=[]
                
                attributes=tokenlist.metadata
                #print(attributes, attributes.keys())
                arr.append(attributes['sent_id'])
                arr.append(attributes['sound_url'])
                
                #dict_tokens=dict(token.items())
                form, upos, head, deprel, AlignBegin, AlignEnd=[],[],[],[],[],[]
                
                for token in tokenlist:
                    token_items=dict(token.items())
                    form.append(token_items['form'])
                    upos.append(token_items['upos'])
                    head.append(token_items['head'])
                    deprel.append(token_items['deprel'])
                    AlignBegin.append(token_items['misc']['AlignBegin'])
                    AlignEnd.append(token_items['misc']['AlignEnd'])


                

                
                speech_start=AlignBegin[0]
                speech_end=AlignEnd[-1]

                form=' '.join(str(x).upper() for x in form)
                upos=' '.join(str(x) for x in upos)
                head=' '.join(str(x) for x in head)
                deprel=' '.join(str(x) for x in deprel)
                AlignBegin=' '.join(str(x) for x in AlignBegin)
                AlignEnd=' '.join(str(x) for x in AlignEnd)

                arr.extend([form, upos, head, deprel, AlignBegin, AlignEnd])
            
            
                arr.append(speech_start)
                arr.append(speech_end)
                
                num_records+=1
                arr_tokenlist.append(arr)
        
        arr_tokenlist=list(arr_tokenlist)
        self.df=pd.DataFrame(arr_tokenlist, columns=['id', 'wav', 'wrd', 'pos', 'gov', 'dep', 'begin_time', 'end_time', 'speech_start', 'speech_end'] )
        end=time.time()
        print(f'Time taken in parsing {num_records} records is ', (end-start), 'seconds')
        return self.df
        
        
    def get_mp3_segment(self, mp3_location, speech_start, speech_end, id_name):
        global input_audio_segmented_path
        location='-1'
        try:
            speech_start_earlier=int(speech_start)-150
            if speech_start_earlier<0:
                speech_start_earlier=int(speech_start)
            audio=pydub.AudioSegment.from_mp3(mp3_location)[int(speech_start_earlier):int(speech_end)]
            if input_audio_segmented_path.exists(): 
                location=input_audio_segmented_path/f'{id_name}.wav'
                audio.export(location, format='wav')
        except Exception as e:
            print('Error in get_mp3_segment')
            print(mp3_location, speech_start, speech_end, id_name)
            print(e )
        
        return str(location)

    def unique_mp3(self):
        global input_audio_complete_path
        start=time.time()

        mp3_list=self.df['wav'].unique()
        for i, mp3 in enumerate(mp3_list): 
            try:
                music=requests.get(mp3)
                file_name=Path(mp3).name
                file_name=file_name.replace('.mp3', f'_{i}.mp3')
                file_path=input_audio_complete_path/f'{file_name}'
                with open(file_path,  'wb') as f:
                    f.write(music.content)
                
                self.mapping_mp3[mp3]=str(file_path)

            except Exception as e:
                print('Error in unique_mp3')
                print(mp3)
                print(e)
            
        end=time.time()
        print('Time for all mp3s is ', (end-start), 'secs')

    def add_mp3_segment(self):
        start=time.time()
        wav_segment=[]
        s=time.time()
        i=0 
        for row in self.df.itertuples():
            i+=1
            try:  
                mp3_location=self.mapping_mp3[row.wav]
                location=self.get_mp3_segment(mp3_location, row.speech_start, row.speech_end, row.id )
                wav_segment.append(location)
                if i%100==0:
                    end=time.time()
                    print(f'Time taken at {i} iteration is ', (end-start)/60, 'mins')
                    start=time.time()
            except Exception as e:
                print('Error in add_mp3_segment')
                print(f'Error at {i} ')
                print(e)

        self.df['wav_segment']=wav_segment

        e=time.time()
        print(f'Time taken in add_mp3_segment as {e-s} seconds ')
        return self.df
        
    


# In[91]:

input_train_path=Path("UD_Data")
input_train_path.mkdir(parents=True, exist_ok=True)

print(f'This code needs conllu file in the present folder with names as mentioned conllu_parse.parse ')

for file_type in ['train', 'dev', 'test']:



    input_audio_complete_path=Path(f"UD_Data/Entire_Audio_{file_type}/")
    input_audio_complete_path.mkdir(parents=True, exist_ok=True)

    input_audio_segmented_path=Path(f'UD_Data/Audio_earlier_{file_type}/')
    input_audio_segmented_path.mkdir(parents=True, exist_ok=True)

    conllu_parse=Conllu_parse()
    df=conllu_parse.parse(f"pcm_nsc-ud-{file_type}.conllu")
    conllu_parse.unique_mp3()
    df=conllu_parse.add_mp3_segment()


    df['wav']=df['wav_segment'].copy()
    print('num_of_records, all', len(df) )
    df['duration']=(df['speech_end'].apply(lambda x:int(x))-df['speech_start'].apply(lambda x:int(x)))/1000
    df=df.loc[df['duration']>0]
    df.reset_index(drop=True, inplace=True)
    print('num of records with duration>0', len(df) )

    df.drop(columns=['wav_segment', 'duration'], axis=1, inplace=True)

    df_csv=df.copy()


    df_csv['ID']=df_csv['wav'].apply(lambda x: Path(x).stem)
    df_csv['duration']=(df_csv['speech_end'].apply(lambda x:int(x))-df_csv['speech_start'].apply(lambda x:int(x)))/1000
    df_csv=df_csv.loc[:, ['ID', 'duration', 'wav', 'wrd', 'pos', 'gov', 'dep']]
    df_csv.to_csv(f'UD_Data/{file_type}.csv', index=False)





