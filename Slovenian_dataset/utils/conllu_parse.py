
import conllu
import pydub
from collections import deque
import pandas as pd
import requests
import time
import pydub

from pydub import AudioSegment
from pathlib import Path


class Conllu_parse:

    def __init__(self, input_audio_path):
        self.df = None
        self.mapping_mp3 = {}
        self.input_audio_path=input_audio_path
        pass

    def parse(self, input_file):
        start = time.time()

        arr_tokenlist = deque()
        num_records = 0

        with open(input_file, "r", encoding="utf-8") as data_file:
            for tokenlist in conllu.parse_incr(data_file):
                # print(tokenlist[0], len(tokenlist))
                arr = []

                attributes = tokenlist.metadata
                # print(attributes, attributes.keys())
                arr.append(attributes['sent_id'])
                arr.append(attributes['sound_url'])

                # dict_tokens=dict(token.items())
                form, upos, head, deprel = [], [], [], []

                for token in tokenlist:
                    token_items = dict(token.items())
                    form.append(token_items['form'])
                    upos.append(token_items['upos'])
                    head.append(token_items['head'])
                    deprel.append(token_items['deprel'])

                form = ' '.join(str(x) for x in form)
                upos = ' '.join(str(x) for x in upos)
                head = ' '.join(str(x) for x in head)
                deprel = ' '.join(str(x) for x in deprel)

                arr.extend([form, upos, head, deprel])

                num_records += 1
                arr_tokenlist.append(arr)

        arr_tokenlist = list(arr_tokenlist)
        self.df = pd.DataFrame(arr_tokenlist,
                               columns=['ID', 'sound_url', 'wrd', 'pos', 'gov', 'dep'])
        end = time.time()
        #print(f'Time taken in parsing {num_records} records is ', (end - start), 'seconds')
        return self.df

    def download_mp3(self, mp3_link):


        try:
            music = requests.get(mp3_link)
            file_name = Path(mp3_link).name

            file_path = self.input_audio_path / f'{file_name}'
            with open(file_path, 'wb') as f:
                f.write(music.content)

            return file_path

        except Exception as e:
            print(mp3_link)
            print(e)

    def add_mp3_segment(self):
        start = time.time()
        wav_segment = []
        duration = []
        s = time.time()
        i = 0
        for row in self.df.itertuples():
            i += 1
            mp3_link = row.sound_url
            try:
                audio_location = self.download_mp3(mp3_link)
                audio = AudioSegment.from_file(audio_location)
                wav_segment.append(audio_location)
                duration.append(audio.duration_seconds)

                if i % 100 == 0:
                    end = time.time()
                    #print(f'Time taken at {i} iteration is ', (end - start) / 60, 'mins')
                    start = time.time()

            except Exception as e:
                print(f'Error at {i} ')
                print(e)

        self.df['wav'] = wav_segment
        self.df['duration'] = duration

        e = time.time()
        #print(f'Time taken in add_mp3_segment as {e - s} seconds ')
        return self.df








