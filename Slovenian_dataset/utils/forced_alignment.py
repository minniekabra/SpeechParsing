import torch
import torchaudio
from typing import List

import IPython

from torchaudio.pipelines import MMS_FA as bundle

import uroman as ur
import re
import pandas as pd

class ForcedAlignment:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = bundle.get_model()
        self.model.to(self.device)
        self.tokenizer = bundle.get_tokenizer()
        self.aligner = bundle.get_aligner()


    def compute_alignments(self, waveform: torch.Tensor, transcript: List[str]):
        with torch.inference_mode():
            emission, _ = self.model(waveform.to(self.device))
            token_spans = self.aligner(emission[0], self.tokenizer(transcript))
        return emission, token_spans

    def _score_word(self, spans):
        return sum(s.score * len(s) for s in spans) / sum(len(s) for s in spans)

    def _score_transcript(self,token_spans):
        score_f=0
        l_f=0

        for span in token_spans:
            score=self._score_word(span)
            l=len(span)
            score_f+=score*l
            l_f+=l


        return score_f/l_f


    def preview_word(self, waveform, spans, num_frames, transcript, sample_rate=bundle.sample_rate):
        ratio = waveform.size(1) / num_frames
        x0 = int(ratio * spans[0].start)
        x1 = int(ratio * spans[-1].end)
        #print(f"{transcript} ({self._score_word(spans):.2f}): {x0 / sample_rate:.3f} - {x1 / sample_rate:.3f} sec")
        segment = waveform[:, x0:x1]
        return IPython.display.Audio(segment.numpy(), rate=sample_rate)

    def preview_transcript(self, waveform, spans, num_frames, transcript, file_path, sample_rate=bundle.sample_rate):
        ratio = waveform.size(1) / num_frames
        x0 = int(ratio * spans[0][0].start)
        x1 = int(ratio * spans[-1][-1].end)
        score=self._score_transcript(spans)
        #print(f"{transcript}"), {_score(spans):.2f}): {x0 / sample_rate:.3f} - {x1 / sample_rate:.3f} sec")
        segment = waveform[:, x0:x1]
        duration=segment.shape[1]/bundle.sample_rate
        #print(type(segment), waveform.shape, segment.shape)
        audio=IPython.display.Audio(segment.numpy(), rate=sample_rate)



        with open(file_path, 'wb') as f:
            f.write(audio.data)

        return file_path, score, duration

    def normalize_uroman(self, text):
        text = text.lower()
        text = text.replace("’", "'")
        text = re.sub("([^a-z' ])", " ", text)
        text = re.sub(' +', ' ', text)
        return text.strip()

    def forward(self, url, transcript, audio_fa_path):

        waveform, sample_rate = torchaudio.load(url)

        if sample_rate!=bundle.sample_rate:
            transform = torchaudio.transforms.Resample(sample_rate, bundle.sample_rate)
            waveform=transform(waveform)

        if waveform.ndim == 2:
            waveform = torch.mean(waveform, dim=0)
        if len(waveform.shape)==1:
            waveform=waveform.reshape([1, len(waveform)])

        transcript=ur.uroman(transcript, 'slv')
        transcript=self.normalize_uroman(transcript)

        transcript = transcript.split()


        emission, token_spans = self.compute_alignments(waveform, transcript)
        num_frames = emission.size(1)

        audio_path, score, duration=self.preview_transcript(waveform, token_spans, num_frames, transcript, audio_fa_path)
        return audio_path, score, duration



