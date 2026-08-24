#!/usr/bin/env python
# coding: utf-8

# In[1]:

#Changes=adding function write_in_order
from __future__ import division,print_function
import conllu
import logging
logger = logging.getLogger(__name__)
import pandas as pd
import sys
sys.path.append('./ParseBrain_sb_latest')


import torch
from tqdm import tqdm
import time
import types
from typing import NamedTuple
import os
os.environ['CUDA_LAUNCH_BLOCKING']="1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

import speechbrain as sb
import torchaudio
from hyperpyyaml import load_hyperpyyaml
from speechbrain.tokenizers.SentencePiece import SentencePiece
from speechbrain.utils.data_utils import undo_padding
from speechbrain.utils.distributed import run_on_main


from torch.utils.data import DataLoader
from speechbrain.dataio.dataloader import LoopedLoader
from parsebrain.dataio.pred_to_file.pred_to_conllu import write_token_dict_conllu
from parsebrain.speechbrain_custom.decoders.ctc import ctc_greedy_decode
from torch.nn.utils.rnn import pad_sequence
import logging

# ---------------------Scoring import----------------------#
from parsebrain.processing.dependency_parsing.graph_based import score_to_tree


# --------------------------------------- Alignment import --------------------------------#
from speechbrain.utils.edit_distance import wer_details_for_batch
from speechbrain.dataio.wer import print_alignments
from natsort import natsorted
from operator import itemgetter
from pathlib import Path
from transformers import Wav2Vec2Model

# ----------------------------------------- Import profiling -------------------------------------------#

import pickle

import json

dict_conllutest_gold=dict()
dict_conllutest_pred=dict()

from conllu import parse_incr
import re
from line_profiler import profile

from speechbrain.utils.epoch_loop import EpochCounter
import yaml

from speechbrain.utils.logger import get_logger

from speechbrain.utils.checkpoints import (
    mark_as_loader,
    mark_as_saver,
    mark_as_transfer,
    register_checkpoint_hooks,
)

import torch.nn.functional as F
import traceback

logger = get_logger(__name__)


INTRA_EPOCH_CKPT_FLAG = "brain_intra_epoch_ckpt"





class ASR(sb.core.Brain):
    """
    This is a subclass of Brain in speechbrain.
    Contains the definition/ behaviour of the model (forward + loss computation)
    """

    def compute_forward(self, batch, stage, idx, epoch):
        """
        This function compute the forward pass of batch.
        It uses the Dep2Label paradigm for dependency parsing

        Parameters
        ----------
        batch : the corresponding row of the CSV file. ( contains the value defined in the pipeline)
        ["id", "sig", "tokens_bos", "tokens_eos", "tokens", "wrd", "pos_tensor", "govDep2label", "depDep2Label"]
        stage : TRAIN, DEV, TEST. Allow for specific computation based on the stage.

        Returns
        p_ctc : The probability of a given character in this frame [batch, time, char_alphabet]
        wav_lens : the lentgh of the wav file
        p_depLabel : the probablity of the syntactic functions [batch, max(seq_len), dep_alphabet]
        p_govLabel : the probablity of the head [batch, max(seq_len), gov_alphabet]
        p_posLabel : the probablity of the part of speech : [batch, max(seq_len), POS_alphabet]
        seq_len : the length of each dependency parsing element of the batch (audio word embedding lentgh)
        -------

        """

        

        #import pudb; pudb.set_trace()
        #batch = batch.to(self.device) #PNR
        
        wavs, wav_lens = batch.sig
        
        tokens, tokens_lens = batch.tokens
        
        tokens_bos, _ = batch.tokens_bos
        
        wavs, wav_lens = wavs.to(self.device), wav_lens.to(self.device)
        

        # Forward pass ASR
        
        batch_size = wavs.shape[0]

        feats = self.modules.wav2vec2(wavs)[-1]

        logits = self.modules.ctc_lin(feats)  # [batch,time,oup_neurons]

        
        p_ctc = self.hparams.log_softmax(logits)
        
        # Forward pass dependency parsing
        result = {"p_ctc": p_ctc, "wav_lens": wav_lens}
        #print(result)
        
        with open(self.hparams.batch_id_locn, 'a') as f:
            f.write('\n')
            f.write(f'epoch: {epoch}; batch: {idx}; id: {batch.id}; p_ctc: {p_ctc.shape},  wav_lens: {wav_lens.shape}, p_ctc_smp: {p_ctc[0][0][:10]},  wav_lens: {wav_lens} ')
        
        if self.is_training_syntax:
            self.global_iter+=1
            
            
            sequence, mapFrameToWord = ctc_greedy_decode(
                p_ctc, wav_lens, space_id= self.hparams.space_index, blank_id=self.hparams.blank_index 
            )
            
            input_dep, seq_len = self.create_inputDep_mean(feats, mapFrameToWord)
            #print('input_dep', input_dep.shape)
            
            # Add a dummy root embedding. Important for graph based computation.
            embedding_root = self.modules.embedding_root(
                torch.zeros((batch_size, 1)).to(self.device)
            ).to(self.device)
            input_dep = torch.cat((embedding_root, input_dep), dim=1)
            # Need to add one to the seq len since we added the dummy root.
            

            xx = torch.ones((batch_size)).to(self.device)
            seq_len = torch.add(seq_len.to(self.device), xx).to(
                dtype=torch.long, device=self.device
            )

            batch_len = input_dep.shape[0]
            # init hidden to zeros for each sentence
            #features, _ = self.modules.rnn(input_dep)
            
            pos_scores, arc_scores, dep_scores = self.modules.graph_parser(input_dep)
            arc_scores = self.hparams.log_softmax(arc_scores)
            dep_scores = self.hparams.log_softmax(dep_scores)

            

            result_parsing = {
                "pos_scores": pos_scores,
                "dep_scores": dep_scores,
                "arc_scores": arc_scores,
                "seq_len": seq_len,
            }
            result = {**result, **result_parsing}


            
        return result

    
    def create_inputDep_mean(self, feats, mapFrameToWord):
        
        """
        Compute the word audio embedding
        Parameters
        ----------
        x : The encoder representation output ( 1 frame per 20ms with wav2vec )
        mapFrameToWord : The mapping of frame to word from the CTC module.
    
        Returns
        batch : The padded batch of word audio embedding [batch, max(seq_len)]
        seq_len : the length of each element of the batch
        -------
    
        """
        
        batch = []
        
        for i, (rep, map) in enumerate(
            zip(feats, mapFrameToWord)
        ):  # for 1 element on the batch do :
            map = torch.Tensor(map)
            uniq = torch.unique(map)
            #print('map', map)
            #print('uniq', uniq)
            fusionedRep = []
            
            
            # For each word find the limit of the relevant sequence of frames
            for e in uniq:
                # ignore 0, if empty tensor, try with everything (i.e correspond to transition of words)
                if e.item() == 0 and len(uniq) > 1:
                    continue
                relevant_column = (map == e).nonzero(as_tuple=False)
                #print('e', e)
                #print('relevant_column', relevant_column)
                min_ = torch.min(relevant_column)
                max_ = torch.max(relevant_column)
                #print(f'min {min}, max {max}')
                # should not break autograd https://discuss.pytorch.org/t/select-columns-from-a-batch-of-matrices-by-index/85321/3
                frames = rep[min_ : max_ + 1, :].unsqueeze(0)
                embedding_mean=frames[0].mean(axis=0)
                #print(f'rep {rep.shape}')
                #print(f'frames {frames.shape}')
                #embedding_last=frames[0][-1]
                fusionedRep.append(embedding_mean)

                '''

                if self.global_iter>=200 and self.global_iter<205:
                    print(f'frames {frames.shape}')
                    print(f'embedding_mean {embedding_mean.shape}')
                    print(f'fusionedRep {len(fusionedRep)}')
                
                '''
                
                
            batch.append(torch.stack(fusionedRep))
            #print(f"Last tensor shape : {batch[-1].shape}")
        seq_len = [len(e) for e in batch]
        batch = torch.reshape(
            pad_sequence(batch, batch_first=True),
            (len(mapFrameToWord), -1, embedding_mean.shape[0] ),
        )
        #print('batch ', batch.shape)
        #print('seq_len ', seq_len)
        return batch, torch.Tensor(seq_len)



    def compute_objectives_syntax(
        self, predicted_words, p_depLabel, p_govLabel, p_posLabel, seq_len, batch
    ):
        ids = batch.id
        batch_size = len(ids)
        
        #logger.info('batch dir')
        #logger.info(dir(batch))
        #logger.info('batch.dep_tokens')
        #logger.info(batch.dep_tokens)
        
        gold_dep_o = batch.dep_tokens[0]  # get tensor from padded data class
        gold_head_o = batch.head[0]
        gold_pos_o = batch.pos_tokens[0]
        tokens, tokens_lens = batch.tokens
        target_words = undo_padding(tokens, tokens_lens)
        target_words = self.tokenizer(target_words, task="decode_from_list")



        #logger.info('gold_dep initially')
        #logger.info(gold_dep)
        try:
            # No len mismatch beetwen pred and target. Using speechrbain alignment
            allowed = 0
            # and dynamic alignment_oracle based on the segmentation of the ASR predictions
            # 1 is allowed in case of inerstion of 1 empty string at the end (happen rarely)

            wer_details_alig = wer_details_for_batch(
                ids=ids,
                refs=target_words,
                hyps=predicted_words,
                compute_alignments=True,
            )
            # format  [('=', 0, 0), ('D', 1, None), ('=', 2, 1), ('S', 3, 2), ('I', None, 3)]
            # ie : (type of token, gold_position, system_position)
            wer_alig = [a["alignment"] for a in wer_details_alig]
            # [1:] because of root inserted in the begining, do not take into account for alignment_oracle.
            (
                gold_head,
                gold_dep,
                gold_pos,
            ) = self.hparams.oracle.find_best_tree_from_alignment(
                wer_alig,
                [x[1:] for x in gold_head_o.tolist()],
                [x[1:] for x in gold_dep_o.tolist()],
                [x[1:] for x in gold_pos_o.tolist()],
            )


            #logger.info('gold_dep after second change')
            #logger.info(gold_dep)
            
            gold_dep = pad_sequence(gold_dep, batch_first=True).to(self.device)
            gold_head = pad_sequence(gold_head, batch_first=True).to(self.device)
            gold_pos = pad_sequence(gold_pos, batch_first=True).to(self.device)
            
            #logger.info('gold_dep after third change')
            #logger.info(gold_dep)

            root_dep = torch.full(
                (batch_size, 1), fill_value=dep_label_dict.get("ROOT")
            ).to(self.device)
            gold_dep = torch.cat((root_dep, gold_dep), dim=1)
            root_head = torch.full((batch_size, 1), fill_value=0).to(self.device)
            gold_head = torch.cat((root_head, gold_head), dim=1)
            root_pos = torch.full((batch_size, 1), fill_value=pos_dict.get("ROOT")).to(
                self.device
            )
            gold_pos = torch.cat((root_pos, gold_pos), dim=1)
            
            #logger.info('root_dep')
            #logger.info(root_dep)
            
            #logger.info('gold_dep after fourth change')
            #logger.info(gold_dep)

            # add value for root

            try:
                num_padded_deps = gold_head.shape[1]
                num_deprels = p_depLabel.shape[-1]
                # Need to add one to sequence len because of root.

                loss_pos = self.hparams.posLabel_cost(
                    p_posLabel, gold_pos, length=seq_len, allowed_len_diff=allowed
                )
                loss_arc = self.hparams.govLabel_cost(
                    p_govLabel,
                    gold_head,
                    length=seq_len,
                    allowed_len_diff=allowed,
                )

                # label loss, must not take into account the non existing arc
                # we replace the value of padding with 0
                positive_heads = gold_head.masked_fill(
                    gold_head.eq(self.hparams.LABEL_PADDING), 0
                )
                heads_selection = positive_heads.view(batch_size, num_padded_deps, 1, 1)
                # [batch, n_dependents, 1, n_labels]
                heads_selection = heads_selection.expand(
                    batch_size, num_padded_deps, 1, num_deprels
                )
                # [batch, n_dependents, 1, n_labels]
                # squeeze dim is given to preserve the batch size in case of end of epoch
                # where batc might be equal to 1
                predicted_labels_scores = torch.gather(
                    p_depLabel, -2, heads_selection
                ).squeeze(dim=2)

                
                loss_deprel = self.hparams.depLabel_cost(
                    predicted_labels_scores,
                    gold_dep,
                    length=seq_len,
                    allowed_len_diff=allowed,
                )
            except Exception as e:
                print(e, flush=True)
                print(batch.id, flush=True)
                print(gold_head, flush=True)
                print(gold_dep, flush=True)
                print(gold_pos, flush=True)
                raise ValueError() from e
        except Exception as e:
            print('Exception compute_objectives_syntax', flush=True)
            print(f'e {e}', flush=True)
            print(f'batch.id {batch.id}', flush=True)
            if 'wer_alig' in locals():
                print(f'wer_alig {wer_alig}', flush=True)
            print(f'gold_dep_o {gold_dep_o}', flush=True)
            print(f'gold_head_o {gold_head_o}', flush=True)
            print(f'gold_pos_o {gold_pos_o}', flush=True)
            print('\n', flush=True)


            #raise ValueError() from e

        return {
            "loss_gov": loss_arc,
            "loss_dep": loss_deprel,
            "loss_pos": loss_pos,
        }

    def compute_objectives(self, predictions, batch, stage):
        
        """
        if self.is_training_syntax:
            p_ctc, wav_lens, p_depLabel, p_govLabel, p_posLabel, seq_len = predictions
        else:
            p_ctc, wav_lens = predictions
        """

        
        ids = batch.id

        tokens, tokens_lens = batch.tokens


        loss = self.hparams.ctc_cost(
            predictions["p_ctc"], tokens, predictions["wav_lens"], tokens_lens
        )
        #print('stage ', stage)
        #print('self.is_training_syntax ', self.is_training_syntax )
        #print('loss ', loss)
        # maybe add penalty based on the different of numbers of tokens, only during syntax
        if self.is_training_syntax:
            sequence = sb.decoders.ctc_greedy_decode(
                predictions["p_ctc"],
                predictions["wav_lens"],
                blank_id=self.hparams.blank_index,
            )
            predicted_words = self.tokenizer(sequence, task="decode_from_list")
            for i, sent in enumerate(predicted_words):
                for w in sent:
                    if w == "":
                        predicted_words[i] = [w for w in sent if w != ""]
                        if len(predicted_words[i]) == 0:
                            predicted_words[i].append("EMPTY_ASR")
            # maybe add penalty based on the different of numbers of tokens, only during syntax
            # penalty_score = 

            

            loss_dict = self.compute_objectives_syntax(
                predicted_words,
                predictions["dep_scores"],
                predictions["arc_scores"],
                predictions["pos_scores"],
                predictions["seq_len"],
                batch,
            )
            loss = (
                loss * 0.4
                + loss_dict["loss_gov"] * 0.2
                + loss_dict["loss_dep"] * 0.2
                + loss_dict["loss_pos"] * 0.2
            )

            
        if sb.Stage.TRAIN == stage:
            # need to get predicted words
            
            sequence = sb.decoders.ctc_greedy_decode(
                predictions["p_ctc"],
                predictions["wav_lens"],
                blank_id=self.hparams.blank_index,
            )
            
            predicted_words = self.tokenizer(sequence, task="decode_from_list")
            for i, sent in enumerate(predicted_words):
                for w in sent:
                    if w == "":
                        predicted_words[i] = [w for w in sent if w != ""]
                        if len(predicted_words[i]) == 0:
                            predicted_words[i].append("EMPTY_ASR")

            target_words = undo_padding(tokens, tokens_lens)
            target_words = self.tokenizer(target_words, task="decode_from_list")
            self.wer_metric_train.append(ids, predicted_words, target_words)
            self.cer_metric_train.append(ids, predicted_words, target_words)

            wer_details_train = wer_details_for_batch(
                ids=ids,
                refs=target_words,
                hyps=predicted_words,
                compute_alignments=True,
            )


            for wer_detail in wer_details_train:
                ID=wer_detail['key']
                self.stage_wer_details_train[ID]=wer_detail




            if self.is_training_syntax:
                #print('Training stage ',f'predictions {predictions}')
                p_arc_scores=torch.clone(predictions['arc_scores']).detach()
                p_dep_scores=torch.clone(predictions['dep_scores']).detach()
                p_pos_scores=torch.clone(predictions['pos_scores']).detach()
                p_seq_len=torch.clone(predictions['seq_len']).detach()

                
                #print(f'p_arc_scores {p_arc_scores}')
                #print(f'p_dep_scores {p_dep_scores}')

                for a_scores, d_scores, p_scores, seq_len, form, sent_id in zip(
                    p_arc_scores, p_dep_scores, p_pos_scores, p_seq_len,
                    predicted_words,
                    batch.id,
                ):
                    tree = score_to_tree(
                        a_scores[:seq_len, :seq_len],
                        d_scores[:seq_len, :seq_len, :],
                        p_scores[:seq_len, :],
                        sent_id=sent_id,
                        greedy=False,
                        root_in_form=False,
                        form=form,
                        reverse_pos_dict=reverse_pos_dict,
                        reverse_dep_label_dict=reverse_dep_label_dict,
                    )

                    self.result_trees.append(tree)




            
        
        if sb.Stage.TRAIN != stage:
            # need to get predicted words
            if not self.is_training_syntax:
                sequence = sb.decoders.ctc_greedy_decode(
                    predictions["p_ctc"],
                    predictions["wav_lens"],
                    blank_id=self.hparams.blank_index,
                )
                predicted_words = self.tokenizer(sequence, task="decode_from_list")
                for i, sent in enumerate(predicted_words):
                    for w in sent:
                        if w == "":
                            predicted_words[i] = [w for w in sent if w != ""]
                            if len(predicted_words[i]) == 0:
                                predicted_words[i].append("EMPTY_ASR")

            target_words = undo_padding(tokens, tokens_lens)
            target_words = self.tokenizer(target_words, task="decode_from_list")
            self.wer_metric.append(ids, predicted_words, target_words)
            self.cer_metric.append(ids, predicted_words, target_words)


            wer_details = wer_details_for_batch(
                ids=ids,
                refs=target_words,
                hyps=predicted_words,
                compute_alignments=True,
            )

            for wer_detail in wer_details:
                ID=wer_detail['key']
                self.stage_wer_details[ID]=wer_detail
            

            if self.is_training_syntax:
                #print('Validation stage ',f'predictions {predictions}')
                for a_scores, d_scores, p_scores, seq_len, form, sent_id in zip(
                    predictions["arc_scores"],
                    predictions["dep_scores"],
                    predictions["pos_scores"],
                    predictions["seq_len"],
                    predicted_words,
                    batch.id,
                ):
                    tree = score_to_tree(
                        a_scores[:seq_len, :seq_len],
                        d_scores[:seq_len, :seq_len, :],
                        p_scores[:seq_len, :],
                        sent_id=sent_id,
                        greedy=False,
                        root_in_form=False,
                        form=form,
                        reverse_pos_dict=reverse_pos_dict,
                        reverse_dep_label_dict=reverse_dep_label_dict,
                    )
                    self.result_trees.append(tree)
        self.ids_successful.extend(batch.id)
        return loss

    # --------------------------------------------------------------------------------------#

    def init_optimizers(self):
        "Initializes the wav2vec2 optimizer and model optimizer"
        self.wav2vec_optimizer = self.hparams.wav2vec_opt_class(
            self.modules.wav2vec2.parameters()
        )
        self.model_optimizer = self.hparams.model_opt_class(
            self.hparams.model.parameters()
        )

        if self.checkpointer is not None:
            self.checkpointer.add_recoverable("wav2vec_opt", self.wav2vec_optimizer)
            self.checkpointer.add_recoverable("modelopt", self.model_optimizer)

    def count_param_module(self):
        parameters_dict={}
        for key, value in self.modules.items():
            print(key)
            key_parameters=sum(p.numel() for p in value.parameters())
            print( sum(p.numel() for p in value.parameters()) )
            parameters_dict[key]=key_parameters
        return parameters_dict

    @property
    def _optimizer_step_limit_exceeded(self):
        return (
            self.optimizer_step_limit is not None
            and self.optimizer_step >= self.optimizer_step_limit
        )

    
    def print_memory(self, stage):
        allocated = torch.cuda.memory_allocated() / 1024 ** 2  # in MB
        reserved = torch.cuda.memory_reserved() / 1024 ** 2    # in MB
        print(f"[{stage}] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")


    def fit(
        self,
        epoch_counter,
        train_set,
        valid_set=None,
        progressbar=None,
        train_loader_kwargs={},
        valid_loader_kwargs={},
    ):
        """Iterate epochs and datasets to improve objective.
        Relies on the existence of multiple functions that can (or should) be
        overridden. The following methods are used and expected to have a
        certain behavior:
        * ``fit_batch()``
        * ``evaluate_batch()``
        * ``update_average()``
        If the initialization was done with distributed_count > 0 and the
        distributed_backend is ddp, this will generally handle multiprocess
        logic, like splitting the training data into subsets for each device and
        only saving a checkpoint on the main process.
        Arguments
        ---------
        epoch_counter : iterable
            Each call should return an integer indicating the epoch count.
        train_set : Dataset, DataLoader
            A set of data to use for training. If a Dataset is given, a
            DataLoader is automatically created. If a DataLoader is given, it is
            used directly.
        valid_set : Dataset, DataLoader
            A set of data to use for validation. If a Dataset is given, a
            DataLoader is automatically created. If a DataLoader is given, it is
            used directly.
        train_loader_kwargs : dict
            Kwargs passed to `make_dataloader()` for making the train_loader
            (if train_set is a Dataset, not DataLoader).
            E.G. batch_size, num_workers.
            DataLoader kwargs are all valid.
        valid_loader_kwargs : dict
            Kwargs passed to `make_dataloader()` for making the valid_loader
            (if valid_set is a Dataset, not DataLoader).
            E.g., batch_size, num_workers.
            DataLoader kwargs are all valid.
        progressbar : bool
            Whether to display the progress of each epoch in a progressbar.
        """

        

        if not (
            isinstance(train_set, DataLoader) or isinstance(train_set, LoopedLoader)
        ):
            print('train_set DataLoader')
            train_set = self.make_dataloader(
                train_set, stage=sb.Stage.TRAIN, **train_loader_kwargs
            )
            print(dir(train_set) )
            #train_set.to_pickle('./train_set.pkl')
            print(train_set, type(train_set))
        if valid_set is not None and not (
            isinstance(valid_set, DataLoader) or isinstance(valid_set, LoopedLoader)
        ):
            valid_set = self.make_dataloader(
                valid_set,
                stage=sb.Stage.VALID,
                ckpt_prefix=None,
                **valid_loader_kwargs,
            )

        self.on_fit_start()

        if progressbar is None:
            progressbar = not self.noprogressbar

        # Iterate epochs
        is_training_syntax_change=0
        for epoch in epoch_counter:

            wav2vec2_model=hparams['wav2vec2']  
            
            # Training stage
            
            self.on_stage_start(sb.Stage.TRAIN, epoch)
            self.modules.train()

            # Reset nonfinite count to 0 each epoch
            self.nonfinite_count = 0

            if self.train_sampler is not None and hasattr(
                self.train_sampler, "set_epoch"
            ):
                self.train_sampler.set_epoch(epoch)

            # Time since last intra-epoch checkpoint
            last_ckpt_time = time.time()

            # Only show progressbar if requested and main_process
            enable = progressbar and sb.utils.distributed.if_main_process()
            with tqdm(
                train_set,
                initial=self.step,
                dynamic_ncols=True,
                disable=not enable,
            ) as t:
                #print('t', t)
                #print('t type',type(t))
                print('self.step', self.step)
                for idx, batch in enumerate(t):
                    with open(self.hparams.epoch_locn, 'a') as f:
                        f.write('\n')
                        f.write(f'epoch: {epoch}; batch: {idx}; ')
                    try:
                        if self._optimizer_step_limit_exceeded:
                            logger.info("Train iteration limit exceeded")
                            break
                        #self.print_memory(f"Epoch {epoch} | Batch {idx} - Start")

                        self.step += 1
                        loss = self.fit_batch(batch, idx, epoch)
                        #self.print_memory("After fit_batch")
                        self.avg_train_loss = self.update_average(loss, self.avg_train_loss)
                        #self.print_memory("After avg_train_loss")
                        t.set_postfix(train_loss=self.avg_train_loss)
    
                        # Debug mode only runs a few batches
                        if self.debug and self.step == self.debug_batches:
                            break
    
                        if (
                            self.checkpointer is not None
                            and self.ckpt_interval_minutes > 0
                            and time.time() - last_ckpt_time
                            >= self.ckpt_interval_minutes * 60.0
                        ):
                            # This should not use run_on_main, because that
                            # includes a DDP barrier. That eventually leads to a
                            # crash when the processes'
                            # time.time() - last_ckpt_time differ and some
                            # processes enter this block while others don't,
                            # missing the barrier.
                            if sb.utils.distributed.if_main_process():
                                self._save_intra_epoch_ckpt()
                            last_ckpt_time = time.time()
                        with open(self.hparams.epoch_locn, 'a') as f:
                            f.write('Error: No Error')
                    except Exception as e:
                        print(f'in fit (train) Exception', flush=True)
                        print(f'batch.id {batch.id}', flush=True)
                        print(f'e {e}', flush=True)
                        traceback.print_exc()
                        print('\n', flush=True)


            # Run train "on_stage_end" on all processes
            self.on_stage_end(sb.Stage.TRAIN, self.avg_train_loss, epoch)
            #self.print_memory("After on stage end")
            self.avg_train_loss = 0.0
            self.step = 0

            
            # Do validation stage only 1/freq_valid times
            try:
                freq_valid = self.hparams.freq_valid
            except AttributeError:
                freq_valid = 1
            if freq_valid != 1 and epoch % self.hparams.freq_valid != 0:
                print(
                    f" skipping valid stage for epoch {epoch} (only doing 1/{freq_valid} epochs)"
                )
                continue
            # Validation stage
            if valid_set is not None:

                self.on_stage_start(sb.Stage.VALID, epoch)
                #self.print_memory("After on stage start")
                self.modules.eval()
                avg_valid_loss = 0.0
                with torch.no_grad():
                    for batch in tqdm(
                        valid_set, dynamic_ncols=True, disable=not enable
                    ):

                        try:
                            self.step += 1
                            #self.print_memory("Before  evaluate batch")
                            loss = self.evaluate_batch(batch, stage=sb.Stage.VALID)
                            #self.print_memory("After evaluate_batch")
                            avg_valid_loss = self.update_average(loss, avg_valid_loss)

                            # Debug mode only runs a few batches
                            if self.debug and self.step == self.debug_batches:
                                break
                        except Exception as e:
                            print(f'in fit (valid) Exception', flush=True)
                            print(f'batch.id {batch.id}', flush=True)
                            print(f'e {e}', flush=True)
                            traceback.print_exc()
                            print('\n', flush=True)

                    # Only run validation "on_stage_end" on main process
                    self.step = 0
                    run_on_main(
                        self.on_stage_end,
                        args=[sb.Stage.VALID, avg_valid_loss, epoch],
                    )

            #Early stopping, commenting now

            # Debug mode only runs a few epochs
            if (
                self.debug
                and epoch == self.debug_epochs
                or self._optimizer_step_limit_exceeded
            ):
                break

    def on_fit_start(self):
        """Gets called at the beginning of ``fit()``, on multiple processes
        if ``distributed_count > 0`` and backend is ddp.
        Default implementation compiles the jit modules, initializes
        optimizers, and loads the latest checkpoint to resume training.
        """
        # Run this *after* starting all processes since jit modules cannot be
        # pickled.
        #self._compile_jit()
        self._compile()

        # Wrap modules with parallel backend after jit
        self._wrap_distributed()

        # Initialize optimizers after parameters are configured
        self.init_optimizers()
        
        self.global_iter=0

        for i, [n, p] in enumerate(self.modules.wav2vec2.named_parameters()):
            if re.search('blocks.1.*.attn.qkv', n):
                print(n, p.mean().item(), flush=True)


        for i, [n, p] in enumerate(self.modules.ctc_lin.named_parameters()):
            print(n, p)

        print('\n')
        
        

        # Load latest checkpoint to resume training if interrupted
        if self.checkpointer is not None:
            ckpt = self.checkpointer.recover_if_possible(
                # Only modification is : load which module are activated from checkpoint
                #device=torch.device(self.device)
            )
            if ckpt is not None:
                self.is_training_syntax = ckpt.meta["is_training_syntax"]



    def on_evaluate_start(self, max_key=None, min_key=None):
        """Gets called at the beginning of ``evaluate()``
        Default implementation loads the best-performing checkpoint for
        evaluation, based on stored metrics.
        Arguments
        ---------
        max_key : str
            Key to use for finding best checkpoint (higher is better).
            By default, passed to ``self.checkpointer.recover_if_possible()``.
        min_key : str
            Key to use for finding best checkpoint (lower is better).
            By default, passed to ``self.checkpointer.recover_if_possible()``.
        """
        # Recover best checkpoint for evaluation
        if self.checkpointer is not None:
            ckpt = self.checkpointer.recover_if_possible(
                max_key=max_key,
                min_key=min_key
                #device=torch.device(self.device),
            )
            if ckpt is not None:
                self.is_training_syntax = ckpt.meta["is_training_syntax"]

    def _save_intra_epoch_ckpt(self):
        """Saves a CKPT with specific intra-epoch flag."""
        self.checkpointer.save_and_keep_only(
            end_of_epoch=False,
            num_to_keep=1,
            ckpt_predicate=lambda c: INTRA_EPOCH_CKPT_FLAG in c.meta,
            meta={
                INTRA_EPOCH_CKPT_FLAG: True,
                "is_training_syntax": self.is_training_syntax,
            },
            verbosity=logging.DEBUG,
        )

    def fit_batch(self, batch, idx, epoch):
        """Train the parameters given a single batch in input"""
        if self.auto_mix_prec:

            self.wav2vec_optimizer.zero_grad()
            self.model_optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                #self.print_memory('Before compute_forward')
                outputs = self.compute_forward(batch, sb.Stage.TRAIN, idx, epoch)
                #self.print_memory('After compute_forward')
                loss = self.compute_objectives(outputs, batch, sb.Stage.TRAIN)
            
            #self.print_memory("Before backward")

            self.scaler.scale(loss).backward()
            #self.print_memory("Before optimizer step")

            self.scaler.unscale_(self.wav2vec_optimizer)
            self.scaler.unscale_(self.model_optimizer)

            check_gradient_oup=self.check_gradients()
            #print('self.check_gradients() ',check_gradient_oup)

            #if check_gradient_oup:
                #print('After self.check_gradients() ')
            self.scaler.step(self.wav2vec_optimizer)
            self.scaler.step(self.adam_optimizer)

            self.scaler.update()
            #self.print_memory("After optimizer step")

        else:
            #self.print_memory('Before compute_forward')
            outputs = self.compute_forward(batch, sb.Stage.TRAIN, idx, epoch)
            #self.print_memory('After compute_forward')

            loss = self.compute_objectives(outputs, batch, sb.Stage.TRAIN)
            #self.print_memory("Before backward")

            loss.backward()
            #self.print_memory("Before optimizer step")

            check_gradient_oup=self.check_gradients()
            #print('self.check_gradients() ',check_gradient_oup)

            #if check_gradient_oup:
                #print('After self.check_gradients() ')
            self.wav2vec_optimizer.step()
            self.model_optimizer.step()

            self.wav2vec_optimizer.zero_grad()
            self.model_optimizer.zero_grad()
            #self.print_memory("After optimizer step")


        return loss.detach()

    def evaluate_batch(self, batch, stage):
        """Computations needed for validation/test batches"""
        #self.print_memory('In evaluate_batch, before compute forward')
        predictions = self.compute_forward(batch, stage=stage, idx=-1, epoch=-1)
        #self.print_memory('After compute_forward')
        
        with torch.no_grad():
            loss = self.compute_objectives(predictions, batch, stage=stage)
        #self.print_memory('After compute objectives')
        return loss.detach()

    def evaluate(
        self,
        test_set,
        max_key=None,
        min_key=None,
        progressbar=None,
        test_loader_kwargs={},
    ):
        """Iterate test_set and evaluate brain performance. By default, loads
        the best-performing checkpoint (as recorded using the checkpointer).

        Arguments
        ---------
        test_set : Dataset, DataLoader
            If a DataLoader is given, it is iterated directly. Otherwise passed
            to ``self.make_dataloader()``.
        max_key : str
            Key to use for finding best checkpoint, passed to
            ``on_evaluate_start()``.
        min_key : str
            Key to use for finding best checkpoint, passed to
            ``on_evaluate_start()``.
        progressbar : bool
            Whether to display the progress in a progressbar.
        test_loader_kwargs : dict
            Kwargs passed to ``make_dataloader()`` if ``test_set`` is not a
            DataLoader. NOTE: ``loader_kwargs["ckpt_prefix"]`` gets
            automatically overwritten to ``None`` (so that the test DataLoader
            is not added to the checkpointer).

        Returns
        -------
        average test loss
        """

        



        if progressbar is None:
            progressbar = not self.noprogressbar

        # Only show progressbar if requested and main_process
        enable = progressbar and sb.utils.distributed.if_main_process()

        if not (
            isinstance(test_set, DataLoader)
            or isinstance(test_set, LoopedLoader)
        ):
            test_loader_kwargs["ckpt_prefix"] = None
            test_set = self.make_dataloader(
                test_set, sb.Stage.TEST, **test_loader_kwargs
            )
        self.on_evaluate_start(max_key=max_key, min_key=min_key)
        self.on_stage_start(sb.Stage.TEST, epoch=None)
        self.modules.eval()
        avg_test_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(
                test_set,
                dynamic_ncols=True,
                disable=not enable,
                colour=self.tqdm_barcolor["test"],
            ):

                try:
                    self.step += 1
                    loss = self.evaluate_batch(batch, stage=sb.Stage.TEST)
                    avg_test_loss = self.update_average(loss, avg_test_loss)

                    # Debug mode only runs a few batches
                    if self.debug and self.step == self.debug_batches:
                        break
                except Exception as e:
                    print(f'in evaluate (test) Exception', flush=True)
                    print(f'batch.id {batch.id}', flush=True)
                    print(f'e {e}', flush=True)
                    traceback.print_exc()
                    print('\n', flush=True)

            self.on_stage_end(sb.Stage.TEST, avg_test_loss, None)
        self.step = 0
        return avg_test_loss

    def selected_ids_conllu_in_order(self, input_file, output_file, id_to_include):
        dict_tokenids = dict()
        with open(input_file, "r", encoding="utf-8") as infile:
            for i, tokenlist in enumerate(conllu.parse_incr(infile)):
                sent_id = tokenlist.metadata['sent_id']
                dict_tokenids[sent_id] = tokenlist.serialize()

        with  open(output_file, "w", encoding="utf-8") as outfile:
            for id_ in id_to_include:
                tokenlist_info = dict_tokenids[id_]
                outfile.write(tokenlist_info)


    def create_conllu_individualpoints_test(self, output_file, id_to_include, type):

        if type=='gold':
            with  open(output_file, "w", encoding="utf-8") as outfile:
                for id_ in id_to_include:
                    tokenlist_info = self.dict_conllutest_gold[id_]
                    outfile.write(tokenlist_info)

        elif type=='prediction':
            with  open(output_file, "w", encoding="utf-8") as outfile:
                for id_ in id_to_include:
                    tokenlist_info = self.dict_conllutest_pred[id_]
                    outfile.write(tokenlist_info)
        else:
            try:
                raise ValueError(f'Give some value for the argument type - gold or prediction')
            except Exception as error:
                print('Caught this error: ' + repr(error))

    
    def get_WER(self,input_file):
        ID_WER=dict()
        with open(input_file, "r", encoding="utf-8") as f:
            L=f.readlines()
            for i, line in enumerate(L):
                if line.find('%WER')>0:
                    l=line.split(',')
                    data_point=l[0]
                    WER=l[1]
                    WER=float(re.search('\d.*',re.search('WER\s+([\d.]+)',  WER).group()).group())
                    found=1
                    ID_WER[data_point]=WER
        
        return ID_WER
        
                
    
    def selected_ids_wer(self, input_file, output_file, id_to_include):
    
        with open(input_file, "r", encoding="utf-8") as f, open(output_file, "w", encoding="utf-8") as outfile:
            L=f.readlines()
         
            outfile.write('================================================================================')
            outfile.write('\n')
            outfile.write('ALIGNMENTS')
            outfile.write('\n')
            outfile.write('')
            outfile.write('\n')
            outfile.write('Format:')
            outfile.write('\n')
            outfile.write('<utterance-id>, WER DETAILS')
            outfile.write('\n')
            outfile.write('<eps> ; reference  ; on ; the ; first ;  line')
            outfile.write('\n')
            outfile.write('  I   ;     S      ; =  ;  =  ;   S   ;   D  ')
            outfile.write('\n')
            outfile.write(' and  ; hypothesis ; on ; the ; third ; <eps>')
            outfile.write('\n')

            for id_ in id_to_include:
                for i, l in enumerate(L):
                    if id_+',' in l:
                        outfile.write(L[i-1])
                        outfile.write(L[i])
                        outfile.write(L[i+1])
                        outfile.write(L[i+2])
                        outfile.write(L[i+3])
                        break
            

                        
    def get_wrd_len(self, input_file):
        df_wrd_len=pd.read_csv(input_file)
        df_wrd_len['wrd_len']=df_wrd_len['wrd'].apply(lambda x: len(x.split(' ')) )
        ID_wrd_len=dict(zip(df_wrd_len['ID'].to_list(), df_wrd_len['wrd_len']))
            
        return ID_wrd_len
            
    def get_duration(self, input_file):
        df_duration=pd.read_csv(input_file)
        ID_duration=dict(zip(df_duration['ID'].to_list(), df_duration['duration'].to_list()))
            
        return ID_duration

    def write_in_order(self, stage_wer_details, order):
        stage_wer_details_in_order = []
        for ID in order:
            stage_wer_details_in_order.append(stage_wer_details[ID])

        return stage_wer_details_in_order

    def on_stage_start(self, stage, epoch):
        """Gets called at the beginning of each epoch"""


        if stage == sb.Stage.TRAIN:
            self.cer_metric_train = self.hparams.cer_computer()
            self.wer_metric_train = self.hparams.error_rate_computer()
            self.stage_wer_details_train = dict()

            self.result_trees=[]
            self.ids_successful = []
        
        if stage != sb.Stage.TRAIN:
            self.cer_metric = self.hparams.cer_computer()
            self.wer_metric = self.hparams.error_rate_computer()
            self.dep2Label_metrics = self.hparams.dep2Label_computer()
            self.gov2Label_metrics = self.hparams.gov2Label_computer()
            self.stage_wer_details = dict()

            self.result_trees=[]
            self.ids_successful = []
            
    @profile 
    def on_stage_end(self, stage, stage_loss, epoch):
        """Gets called at the end of an epoch."""
        # Compute/store important stats
        
        self.stage_stats = {"loss": stage_loss}



        if stage==sb.Stage.TRAIN:
            goldPath_CoNLLU = self.hparams.train_gold_conllu
            wer_details=self.stage_wer_details_train.copy()
            suffix='train'
        if stage==sb.Stage.TEST:
            goldPath_CoNLLU = self.hparams.test_gold_conllu
            wer_details=self.stage_wer_details.copy()
            suffix='test'
        if stage==sb.Stage.VALID:
            goldPath_CoNLLU = self.hparams.dev_gold_conllu
            wer_details=self.stage_wer_details.copy()
            suffix='dev'

        print(f'stage {stage}', flush=True)
        ids_selected, len_mismatch_ids=self.IDs_wo_wrd_len_diffr(wer_details, goldPath_CoNLLU, self.ids_successful)



        with open(f'{self.hparams.base_folder}/ids_selected_{epoch}_{suffix}.pickle', 'wb') as handle:
            pickle.dump(ids_selected, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open(f'{self.hparams.base_folder}/len_mismatch_ids_{epoch}_{suffix}.pickle', 'wb') as handle:
            pickle.dump(len_mismatch_ids, handle, protocol=pickle.HIGHEST_PROTOCOL)

        #goldPath_CoNLLU = self.hparams.train_gold_conllu
        goldPath_CoNLLU_selected = self.hparams.alig_path + "_conllu_gold_all"
        self.selected_ids_conllu_in_order(goldPath_CoNLLU, goldPath_CoNLLU_selected, ids_selected)
        #goldPath_CoNLLU=goldPath_CoNLLU_selected
        order=ids_selected.copy()



        if stage == sb.Stage.TRAIN:
            self.train_stats=dict()
            self.train_stats['CER_train']=self.cer_metric_train.summarize("error_rate")
            self.train_stats['WER_train']=self.wer_metric_train.summarize("error_rate")
            self.train_stats["loss"]= stage_loss
            #order=self.train_order


            #goldPath_CoNLLU_selected = self.hparams.alig_path + "_conllu_gold"

            self.stage_wer_details_train_inorder = self.write_in_order(self.stage_wer_details_train, order)
            alig_file = self.hparams.alig_path + "_train_all"

            with open(alig_file, "w", encoding="utf-8") as f_out:
                print_alignments(self.stage_wer_details_train_inorder, file=f_out)

            ID_WER = self.get_WER(alig_file)
            df_ID_WER = pd.DataFrame.from_dict(ID_WER, orient='index', columns=['WER']).reset_index(names='ID')
            df_ID_WER.to_csv(alig_file + '.csv')



            if self.is_training_syntax:

                #st = self.hparams.train_output_all_conllu
                #alig_file = self.hparams.alig_path + "_train_all"

                st = self.hparams.train_output_all_conllu

                self._convert_tree_to_conllu()

                with open(st, "w", encoding="utf-8") as f_v:
                    write_token_dict_conllu(self.data_valid, f_v, order=order)

                d = types.SimpleNamespace()
                d.system_file = st
                d.gold_file = goldPath_CoNLLU_selected
                d.alignment_file = alig_file
                d.gold_segmentation = False

                print(f'st {st}')
                print(f'goldPath_CoNLLU_selected {goldPath_CoNLLU_selected}')
                print(f'alig_file {alig_file}')

                metrics_dict = self.hparams.evaluator.evaluate_wrapper(d)

                self.train_stats["LAS"] = metrics_dict["LAS"].f1 * 100
                self.train_stats["UAS"] = metrics_dict["UAS"].f1 * 100
                self.train_stats["SER"] = metrics_dict["seg_error_rate"].precision * 100
                self.train_stats["SENTENCES"] = metrics_dict["Sentences"].precision * 100
                self.train_stats["Tokens"] = metrics_dict["Tokens"].precision * 100
                self.train_stats["UPOS"] = metrics_dict["UPOS"].f1 * 100
            


        else:
            self.stage_stats["CER"] = self.cer_metric.summarize("error_rate")
            
            self.stage_stats["WER"] = self.wer_metric.summarize("error_rate")

            if not self.is_training_syntax:

                if stage == sb.Stage.VALID:
                    alig_file = self.hparams.alig_path + "_valid"
                    #order = self.dev_order
                else:
                    alig_file = self.hparams.alig_path + "_test"
                    #order = self.test_order

                #self.stage_wer_details = natsorted(
                #    self.stage_wer_details, key=itemgetter(*["key"])
                #)

                self.stage_wer_details_inorder = self.write_in_order(self.stage_wer_details, order)

                with open(alig_file, "w", encoding="utf-8") as f_out:
                    print_alignments(self.stage_wer_details_inorder, file=f_out)


            
            # Activate syntax module for training once ASR is good enough
            if self.is_training_syntax:
                if stage == sb.Stage.VALID:
                    st = self.hparams.dev_output_conllu
                    #goldPath_CoNLLU = self.hparams.alig_path + "_conllu_gold"
                    alig_file = self.hparams.alig_path + "_valid"
                    #order = self.dev_order
                else:
                    st = self.hparams.test_output_conllu
                    #goldPath_CoNLLU = self.hparams.alig_path + "_conllu_gold"
                    alig_file = self.hparams.alig_path + "_test"
                    #order = self.test_order

                # write accumulated wer_details.
                #self.stage_wer_details = natsorted(
                #    self.stage_wer_details, key=itemgetter(*["key"])
                #)

                self.stage_wer_details_inorder=self.write_in_order(self.stage_wer_details, order)
                with open(alig_file, "w", encoding="utf-8") as f_out:
                    print_alignments(self.stage_wer_details_inorder, file=f_out)

                self._convert_tree_to_conllu()
                with open(st, "w", encoding="utf-8") as f_v:
                    write_token_dict_conllu(self.data_valid, f_v, order=order)
                self.result_trees = []
                self.data_valid = {}

                d = types.SimpleNamespace()
                d.system_file = st
                d.gold_file = goldPath_CoNLLU_selected
                d.alignment_file = alig_file
                d.gold_segmentation=False
                metrics_dict = self.hparams.evaluator.evaluate_wrapper(d)

                self.stage_stats["LAS"] = metrics_dict["LAS"].f1 * 100
                self.stage_stats["UAS"] = metrics_dict["UAS"].f1 * 100
                self.stage_stats["SER"] = metrics_dict["seg_error_rate"].precision * 100
                self.stage_stats["SENTENCES"] = metrics_dict["Sentences"].precision * 100
                self.stage_stats["Tokens"] = metrics_dict["Tokens"].precision * 100
                self.stage_stats["UPOS"] = metrics_dict["UPOS"].f1 * 100

                
                if stage == sb.Stage.TEST:

                    self.dict_conllutest_gold=dict() 
                    self.dict_conllutest_pred=dict()

                    input_file =goldPath_CoNLLU_selected

                    with open(input_file, "r", encoding="utf-8") as infile:
                        for i, tokenlist in enumerate(conllu.parse_incr(infile)):
                            sent_id = tokenlist.metadata['sent_id']
                            self.dict_conllutest_gold[sent_id] = tokenlist.serialize()

                    input_file = st

                    with open(input_file, "r", encoding="utf-8") as infile:
                        for i, tokenlist in enumerate(conllu.parse_incr(infile)):
                            sent_id = tokenlist.metadata['sent_id']
                            self.dict_conllutest_pred[sent_id] = tokenlist.serialize()


                    df_phrases_stats=pd.DataFrame(columns=['ID', 'WER', 'wrd_len', 'LAS', 'UAS', 'SER', 'SENTENCES', 'Tokens', 'UPOS'])

                    test_csv=self.hparams.test_csv
                    ID_wrd_len=self.get_wrd_len(test_csv)
                    ID_duration=self.get_duration(test_csv)
                    
                    for ID in order:
                        stage_stats_sentence={}
                        id_to_include=[ID]
                        self.create_conllu_individualpoints_test('gold_smp.conllu',id_to_include, 'gold')
                        self.create_conllu_individualpoints_test('Eval_smp', id_to_include, 'prediction')
                        self.stage_wer_details_inorder = self.write_in_order(self.stage_wer_details, id_to_include)
                        with open('alignment_smp', "w", encoding="utf-8") as f_out:
                            print_alignments(self.stage_wer_details_inorder, file=f_out)
                        
                        ID_WER=self.get_WER('alignment_smp')
                        WER=ID_WER[ID]
                        wrd_len=ID_wrd_len[ID]
                        
                        d = types.SimpleNamespace()
                        d.system_file = 'Eval_smp'
                        d.gold_file =  'gold_smp.conllu'
                        d.alignment_file = 'alignment_smp'
                        d.gold_segmentation=False
                    
                        metrics_dict = self.hparams.evaluator.evaluate_wrapper(d)
                        stage_stats_sentence['ID']=[ID]
                        stage_stats_sentence['WER']=[WER]
                        stage_stats_sentence['wrd_len']=[wrd_len]
                        stage_stats_sentence["LAS"] = [metrics_dict["LAS"].f1 * 100]
                        stage_stats_sentence["UAS"] = [metrics_dict["UAS"].f1 * 100]
                        stage_stats_sentence["SER"] = [metrics_dict["seg_error_rate"].precision * 100]
                        stage_stats_sentence["SENTENCES"] = [metrics_dict["Sentences"].precision * 100]
                        stage_stats_sentence["Tokens"] = [metrics_dict["Tokens"].precision * 100]
                        stage_stats_sentence["UPOS"] = [metrics_dict["UPOS"].f1 * 100]
                        df_smp=pd.DataFrame.from_dict(stage_stats_sentence)
                        df_phrases_stats=pd.concat([df_phrases_stats, df_smp])
                        
                            
                            
                    df_phrases_stats.to_csv(hparams['test_stats_file'])
                    

                    #df_phrases_stats=pd.read_csv(hparams['test_stats_file'])
                    
                    WER_list=df_phrases_stats['WER'].to_list()
                    WER_list.sort()
                    n_phrases=len(WER_list)

                    df_phrases_stats.sort_values('WER', ascending=True, inplace=True)
                    df_phrases_stats.reset_index(drop=True, inplace=True)

                    #Group level stats

                
                

                
            try:
                start_syntax_wer = self.hparams.start_syntax_WER
            except:
                start_syntax_wer = 50
            if self.stage_stats["WER"] < start_syntax_wer and not self.is_training_syntax:
                print("activating training syntax")
                self.is_training_syntax = True

            
        # Perform end-of-iteration things, like annealing, logging, etc.
        if stage == sb.Stage.VALID:
            old_lr_model, new_lr_model = self.hparams.lr_annealing_model(
                self.stage_stats["WER"]
            )
            old_lr_wav2vec, new_lr_wav2vec = self.hparams.lr_annealing_wav2vec(
                self.stage_stats["WER"]
            )
            sb.nnet.schedulers.update_learning_rate(self.model_optimizer, new_lr_model)
            sb.nnet.schedulers.update_learning_rate(
                self.wav2vec_optimizer, new_lr_wav2vec
            )
            self.hparams.train_logger.log_stats(
                stats_meta={
                    "epoch": epoch,
                    "lr_model": old_lr_model,
                    "lr_wav2vec": old_lr_wav2vec,
                },
                train_stats=self.train_stats,
                valid_stats=self.stage_stats,
            )
            #wandb_stats = {"epoch": epoch}
            #wandb_stats = {**wandb_stats, **self.stage_stats}  # fuse dict
            #wandb.log(wandb_stats)
            if self.is_training_syntax and "LAS" in self.stage_stats.keys():
                self.checkpointer.save_and_keep_only(
                    meta={
                        "WER": self.stage_stats["WER"],
                        "is_training_syntax": self.is_training_syntax,
                        "LAS": self.stage_stats["LAS"],
                    },
                    max_keys=["LAS"],
                )
            else:
                self.checkpointer.save_and_keep_only(
                    meta={
                        "WER": self.stage_stats["WER"],
                        "is_training_syntax": self.is_training_syntax,
                        "LAS": 0,
                    },
                    min_keys=["WER"],
                )
        elif stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=self.stage_stats,
            )
            for key in self.stage_stats.keys():
                df.loc[1, key]=self.stage_stats[key]
                
            with open(self.hparams.wer_file, "w") as w:
                self.wer_metric.write_stats(w)

    # to debug

    def _convert_tree_to_conllu(self):
        self.data_valid={}
        for tree in self.result_trees:
            s_id = tree["sent_id"]
            self.data_valid[s_id] = {"sent_id": s_id, "sentence": []}
            for i, (edge, pos, f) in enumerate(
                zip(tree["edges"], tree["pos_tags"], tree["form"]), start=1
            ):
                self.data_valid[s_id]["sentence"].append(
                    {
                        "ID": i,
                        "FORM": f,
                        "UPOS": pos,
                        "HEAD": edge[0],
                        "DEPREL": edge[1],
                    }
                )


    def _convert_tree_to_conllu_smp(self, order):
        self.data_valid={}
        for tree in self.result_trees:
            s_id = tree["sent_id"]
            if s_id in order:
                self.data_valid[s_id] = {"sent_id": s_id, "sentence": []}
                for i, (edge, pos, f) in enumerate(
                    zip(tree["edges"], tree["pos_tags"], tree["form"]), start=1
                ):
                    self.data_valid[s_id]["sentence"].append(
                        {
                            "ID": i,
                            "FORM": f,
                            "UPOS": pos,
                            "HEAD": edge[0],
                            "DEPREL": edge[1],
                        }
                    )

    def IDs_wo_wrd_len_diffr(self, wer_details, input_conllu_file, ids_successful):

        ids_successful = dict(zip(ids_successful, [1] * len(ids_successful)))

        id_asr = dict()


        for ID in wer_details:
            wer_ID = wer_details[ID]
            len_gt = len(wer_ID['ref_tokens'])
            id_asr[ID] = len_gt

        id_gt_conllu = dict()
        with open(input_conllu_file, "r", encoding="utf-8") as data_file:
            for tokenlist in conllu.parse_incr(data_file):
                attributes = tokenlist.metadata
                sent_id = attributes['sent_id']
                id_gt_conllu[sent_id] = len(tokenlist)

        len(id_gt_conllu)

        len_mismatch_ids = list()
        len_diffr_dict = dict()
        ids_selected = list()
        for ID in id_asr:
            asr_gt_len = id_asr[ID]
            if ID in id_gt_conllu:
                conllu_gt_len = id_gt_conllu[ID]
                if asr_gt_len != conllu_gt_len:
                    len_mismatch_ids.append(ID)
                    len_diffr = conllu_gt_len - asr_gt_len
                    if len_diffr in len_diffr_dict:
                        len_diffr_dict[len_diffr] += 1
                    else:
                        len_diffr_dict[len_diffr] = 1
                else:
                    if ID in ids_successful:
                        ids_selected.append(ID)

        print(f'len_mismatch_ids {len(len_mismatch_ids)}', flush=True)

        print(f'len_diffr_dict {len_diffr_dict} ', flush=True)

        print(f'ids_successful {len(ids_successful)}, ids_selected {len(ids_selected)}')

        return ids_selected, len_mismatch_ids


# Define custom data procedure
def dataio_prepare(hparams, tokenizer):
    """This function prepares the datasets to be used in the brain class.
    It also defines the data processing pipeline through user-defined functions."""

    # 1. Define datasets
    data_folder = hparams["data_folder"]

    if 'train_data_fracn' not in hparams:
        hparams['train_data_fracn'] = 1.0

    train_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["train_csv"],
        replacements={"data_root": data_folder},
    )

    num_ids = int(train_data.__len__() * hparams['train_data_fracn'])

    if hparams['debug']==True:
        hparams["avoid_if_longer_than"]=1.02


    if hparams["sorting"] == "ascending":
        # we sort training data to speed up training and get better results.
        train_data = train_data.filtered_sorted(
            sort_key="duration",
            key_max_value={"duration": hparams["avoid_if_longer_than"]},
            key_min_value={"duration": hparams["avoid_if_shorter_than"]},
            select_n=num_ids
        )
        # when sorting do not shuffle in dataloader ! otherwise is pointless
        hparams["dataloader_options"]["shuffle"] = False

    elif hparams["sorting"] == "descending":
        train_data = train_data.filtered_sorted(
            sort_key="duration",
            reverse=True,
            key_max_value={"duration": hparams["avoid_if_longer_than"]},
            key_min_value={"duration": hparams["avoid_if_shorter_than"]},
            select_n=num_ids
        )
        # when sorting do not shuffle in dataloader ! otherwise is pointless
        hparams["dataloader_options"]["shuffle"] = False

    elif hparams["sorting"] == "random":
        pass

    else:
        raise NotImplementedError("sorting must be random, ascending or descending")

    print(f'train_data.__len__()  {train_data.__len__()}')

    valid_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["valid_csv"],
        replacements={"data_root": data_folder},
    )
    # We also sort the validation data so it is faster to validate
    valid_data = valid_data.filtered_sorted(sort_key="duration")

    test_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["test_csv"],
        replacements={"data_root": data_folder},
    )

    # We also sort the validation data so it is faster to validate
    test_data = test_data.filtered_sorted(sort_key="duration")

    datasets = [train_data, valid_data, test_data]

    # 2. Define audio pipeline:
    @sb.utils.data_pipeline.takes("wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline(wav):
        """
        Audio Pipeline
        Parameters
        ----------
        wav : the wav file path

        Returns
        resampled : return the raw signal from the file with the right sampling ( 16Khz)
        -------

        """
        #logger.info(wav)
        
        #import pudb; pudb.set_trace()

        info = torchaudio.info(wav)
        sig = sb.dataio.dataio.read_audio(wav)
        #logger.info('sig type')
        #logger.info(type(sig))
        #logger.info('sig shape')
        #logger.info(sig.shape)
        if sig.ndim == 2:
            sig = torch.mean(sig, dim=-1)
        
        #logger.info('sig shape')
        #logger.info(sig.shape)
        if sig.shape[0]<=1:
            logger.info(wav)
            logger.info('sig shape')
            logger.info(sig.shape)
        try:
            resampled = torchaudio.transforms.Resample(
            info.sample_rate,
            hparams["sample_rate"],
        )(sig)
        except Exception as e:
            logger.info(sig)
            logger.info(e)
        #logger.info('resampled shape')
        #logger.info(resampled.shape)
        return resampled

    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline)

    # 3. Define text pipeline:
    @sb.utils.data_pipeline.takes("wrd")
    @sb.utils.data_pipeline.provides(
        "wrd", "tokens_list", "tokens_bos", "tokens_eos", "tokens"
    )
    def text_pipeline(wrd):
        """
        ASR pipeline
        Parameters
        ----------
        wrd : The word contained in the CSV file

        Returns
        tokens_list : the tokenized word list
        token_bos : the tokenized word begining with BOS tag (thus sentence shifted to the right)
        token_eos : the tokenized word ending with EOS tag
        tokens :  the tokenized word tensor
        -------

        """
        yield wrd
        tokens_list = tokenizer.sp.encode_as_ids(wrd)
        yield tokens_list
        tokens_bos = torch.LongTensor([hparams["bos_index"]] + (tokens_list))
        yield tokens_bos
        tokens_eos = torch.LongTensor(tokens_list + [hparams["eos_index"]])
        yield tokens_eos
        tokens = torch.LongTensor(tokens_list)
        yield tokens

    sb.dataio.dataset.add_dynamic_item(datasets, text_pipeline)

    # 4. Define dependency pipeline

    @sb.utils.data_pipeline.takes("pos", "gov", "dep")
    @sb.utils.data_pipeline.provides("pos_tokens", "head", "dep_tokens")
    def syntax_pipeline(pos, head, dep):
        #logger.info('pos')
        #logger.info(pos)
        poss = pos.split(" ")
        poss.insert(0, "ROOT")
        #logger.info('poss')
        #logger.info(poss)
        #logger.info('pos_dict')
        #logger.info(pos_dict)
        pos_tokens = torch.tensor([pos_dict.get(p) for p in poss])
        #logger.info('pos_tokens')
        #logger.info(pos_tokens)
        yield pos_tokens
        he = head.split(" ")
        head = [int(h) for h in he]
        head.insert(0, 0)
        yield torch.tensor(head)
        de = dep.split(" ")
        de.insert(0, "ROOT")
        #logger.info('dep_label_dict')
        #logger.info(dep_label_dict)
        #logger.info('de')
        #logger.info(de)
        dep_token = torch.tensor([dep_label_dict.get(d) for d in de])

        yield dep_token
    #print('calling syntax_pipeline')
    #print('datasets', datasets)
    sb.dataio.dataset.add_dynamic_item(datasets, syntax_pipeline)

    # 4. Set output:
    sb.dataio.dataset.set_output_keys(
        datasets,
        [
            "id",
            "sig",
            "wrd",
            "tokens_bos",
            "tokens_eos",
            "tokens",
            "pos_tokens",
            "head",
            "dep_tokens",
        ],
    )
    return train_data, valid_data, test_data


def get_id_from_CoNLLfile(path):
    """
    Get the sentence id from the conll file in the order
    Will be used to write in the same order for comparaison sakes.
    """
    sent_id = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            if line.startswith("# sent_id"):
                field = line.split("=")
                sent_id.append(field[1].replace(" ", "").replace("\n", ""))
    return sent_id


# In[4]:


def pd_read_col(path, col):
    global col_listoflists
    df=pd.read_csv(path)
    col_list=(df[col].apply(lambda x:x.split(' ') ) ).to_list()
    col_listoflists.extend(col_list)

def get_pos_dict(train_file_path, dev_file_path, test_file_path, col):
    global col_listoflists
    col_listoflists=[]
    pd_read_col(train_file_path, col)
    pd_read_col(dev_file_path, col)
    pd_read_col(test_file_path, col)
    
    col_list_set=set()
    for col_list in col_listoflists:
       for col in col_list:
           col_list_set.add(col)

    pos_dict=dict()
    pos_dict["PADDING"]=0
    col_dict=dict(zip(list(col_list_set), range(1, len(col_list_set)+1) ) )
    pos_dict.update(col_dict)
    
    if "ROOT" not in pos_dict:
        pos_dict['ROOT']=len(pos_dict)
    if "DELETION" not in pos_dict:
        pos_dict['DELETION']=len(pos_dict)
    if "INSERTION" not in pos_dict:
        pos_dict['INSERTION']=len(pos_dict)

    return pos_dict
        

def get_dep_label_dict(train_file_path, dev_file_path, test_file_path, col):
    global col_listoflists
    col_listoflists=[]
    pd_read_col(train_file_path, col)
    pd_read_col(dev_file_path, col)
    pd_read_col(test_file_path, col)
    
    col_list_set=set()
    for col_list in col_listoflists:
       for col in col_list:
           col_list_set.add(col)

    
    dep_label_dict=dict(zip(list(col_list_set), range(len(col_list_set)) ) )
    
    if "ROOT" not in dep_label_dict:
        dep_label_dict['ROOT']=len(dep_label_dict)
    if "__JOKER__" not in dep_label_dict:
        dep_label_dict["__JOKER__"]=len(dep_label_dict)
    if "DELETION" not in dep_label_dict:
        dep_label_dict['DELETION']=len(dep_label_dict)
    if "INSERTION" not in dep_label_dict:
        dep_label_dict['INSERTION']=len(dep_label_dict)

    return dep_label_dict
    


# In[5]:

if __name__ == "__main__":
    print('Run started')
    
    # Load hyperparameters file with command-line overrides

    print(sys.argv)
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])


    print(f'python_script {sys.argv[0]}')
    print('hparams_file', hparams_file)
    print('overrides', overrides)
    train_data_fracn=1
    overrides_basic={'train_data_fracn': 1, 'base_folder': f'Data_{train_data_fracn*100}p'}
    print(f'overrides {overrides_basic}')

    train_data_fracn=1 
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides_basic)
        
    print('train csv file',  hparams['train_csv'] )
    print('valid csv file', hparams['valid_csv'])
    print('test csv file', hparams['test_csv'])

    dep_label = hparams['dep_label']
    pos_ = hparams['pos_']
    reverse_dep_label = hparams['reverse_dep_label']
    reverse_pos_ = hparams['reverse_pos_']

    if hparams['mode']=='train':   

        pos_dict=get_pos_dict(hparams['train_csv'], hparams['valid_csv'], hparams['test_csv'], 'pos')
        reverse_pos_dict = {v: k for k, v in pos_dict.items()}
        print('pos_dict len', len(pos_dict) )
        
        dep_label_dict=get_dep_label_dict(hparams['train_csv'], hparams['valid_csv'], hparams['test_csv'], 'dep')

        print('dep_label_dict len', len(dep_label_dict) )
        reverse_dep_label_dict={v:k for k, v in dep_label_dict.items() }

        with open(f'{dep_label}.pickle', 'wb') as handle:
            pickle.dump(dep_label_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

        with open(f'{pos_}.pickle', 'wb') as handle:
            pickle.dump(pos_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

        with open(f'{reverse_dep_label}.pickle', 'wb') as handle:
            pickle.dump(reverse_dep_label_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

        with open(f'{reverse_pos_}.pickle', 'wb') as handle:
            pickle.dump(reverse_pos_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)


    if hparams['mode']=='eval':
    
        with open(f'{dep_label}.pickle', 'rb') as handle:
            dep_label_dict=pickle.load(handle)

        with open(f'{pos_}.pickle', 'rb') as handle:
            pos_dict=pickle.load(handle)

        with open(f'{reverse_dep_label}.pickle', 'rb') as handle:
            reverse_dep_label_dict=pickle.load(handle)

        with open(f'{reverse_pos_}.pickle', 'rb') as handle:
            reverse_pos_dict=pickle.load(handle)
            

    label_alphabet = [dep_label_dict, pos_dict]
    reverse_label_alphabet = [reverse_dep_label_dict, reverse_pos_dict]
    
    len_dep_label_dict=len(dep_label_dict)
    len_pos_dict=len(pos_dict)

    
    results_dir=Path(hparams['output_folder'])
    results_root_dir=str(results_dir.parts[0])
    print('results_root_dir ', results_root_dir)    
    wav2vec2_model=hparams['wav2vec2']
    
    #print('wav2vec2_model',wav2vec2_model)
    

    
    
    for i, param in enumerate(wav2vec2_model.parameters()):
        wav2vec_hiddensize=param.shape[0]

    for i, param in enumerate(hparams['enc'].parameters() ):
        enc_hiddensize=param.shape[0]
    
    df_train=pd.read_csv(hparams["train_csv"])
    df_dev=pd.read_csv(hparams["valid_csv"])
    df_test=pd.read_csv(hparams["test_csv"])
    pd.concat([df_train, df_dev, df_test]).to_csv(Path(hparams['base_folder'])/'all.csv')
    
    
    tokenizer = SentencePiece(
        model_dir=hparams["save_folder"],
        vocab_size=hparams["output_neurons"],
        annotation_train=(Path(hparams['base_folder'])/'all.csv').as_posix(),
        annotation_read="wrd",
        model_type=hparams["token_type"],
        character_coverage=hparams["character_coverage"],
        user_defined_symbols="0,1,2,3,4,5,6,7,8,9"
    )
    
    output_neurons=tokenizer.sp.vocab_size()
    
    for i in range(tokenizer.sp.vocab_size()):
        if tokenizer.sp.IdToPiece(i)=='▁':
            space_index=i
            break
    

     
    overrides={'number_pos':len_pos_dict, 'num_labels':len_dep_label_dict, 'wav2vec_hiddensize': wav2vec_hiddensize, 'output_neurons': output_neurons, 'space_index':space_index, 'enc_hiddensize': enc_hiddensize }

    overrides.update(overrides_basic)
    
    print('overrides ', overrides)

    
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides)



    print('wav2vec2 model', hparams['wav2vec2'])

    
    
    print('After overrides')
        
    print('number_pos', hparams['number_pos'])
    print('num_labels', hparams['num_labels'])
    print('num_labels', hparams['num_labels'])
    print('output_neurons', hparams['output_neurons'])
    print('blank_index', hparams['blank_index'])

    df=pd.DataFrame(columns=['Method_Details', 'train_data_fracn', 'Files', 'wav2vec2 layers', 'Punctuation', 'results', 'code' ] )
    
    df.loc[1, 'Method_Details']=hparams['Method_Details']
    df.loc[1, 'train_data_fracn']=hparams['train_data_fracn']
    df.loc[1, 'Files']=','.join([hparams['train_csv'], hparams['valid_csv'], hparams['test_csv']])
    df.loc[1, 'wav2vec2 layers']=hparams['wav2vec_layer'] 
    df.loc[1, 'Punctuation']=hparams['Punctuation']
    df.loc[1,'results']=hparams['output_folder']
    df.loc[1,'code']=os.path.abspath(__file__)
       
    
    
    
    
    goldPath_CoNLLU_dev = hparams["dev_gold_conllu"]
    goldPath_CoNLLU_test = hparams["test_gold_conllu"]
    
    # If distributed_launch=True then
    # create ddp_group with the right communication protocol
    
    sb.utils.distributed.ddp_init_group(run_opts)
    #run_opts['device']='cpu'
    
    # Dataset preparation (parsing CommonVoice)
    #from cefcOrfeo_prepare import prepare_cefcOrfeo  # noqa
    
    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )
    
    # Due to DDP, we do the preparation ONLY on the main python process

    
    # Defining tokenizer and loading it
    tokenizer = SentencePiece(
        model_dir=hparams["save_folder"],
        vocab_size=hparams["output_neurons"],
        annotation_train=(Path(hparams['base_folder'])/'all.csv').as_posix(),
        annotation_read="wrd",
        model_type=hparams["token_type"],
        character_coverage=hparams["character_coverage"],
        user_defined_symbols="0,1,2,3,4,5,6,7,8,9"
    )
    
    # Create the datasets objects as well as tokenization and encoding :-D
    train_data, valid_data, test_data = dataio_prepare(hparams, tokenizer)


    # Trainer initialization

    asr_brain = ASR(
        modules=hparams["modules"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )
    parameters_dict=asr_brain.count_param_module()
    
    df.loc[1, 'parameters_dict']=str(parameters_dict)
    
    # Adding objects to trainer.
    # doing this to avoid overwriting the class constructor
    asr_brain.tokenizer = tokenizer
    asr_brain.result_trees = []
    asr_brain.data_valid = {}
    asr_brain.hparams.oracle.set_alphabet(label_alphabet, reverse_label_alphabet)
    asr_brain.is_training_syntax =hparams['is_training_syntax']
    # Diverse information on the data such as PATH and order of sentences.
    asr_brain.dev_order = get_id_from_CoNLLfile(hparams["dev_gold_conllu"])
    asr_brain.test_order = get_id_from_CoNLLfile(hparams["test_gold_conllu"])
    asr_brain.train_order = train_data.data_ids
    encoding = asr_brain.hparams.encoding
    asr_brain.optimizer_step_limit = None
    print('Modules asr_brain', '\n')
    print(asr_brain.modules)

    # Training
    try:
        asr_brain.fit(
            asr_brain.hparams.epoch_counter,
            train_data,
            valid_data,
            train_loader_kwargs=hparams["dataloader_options"],
            valid_loader_kwargs=hparams["test_dataloader_options"],
        )
    except RuntimeError as e:  # Memory Leak
        import gc
    
        for obj in gc.get_objects():
            try:
                if torch.is_tensor(obj) or (
                    hasattr(obj, "data") and torch.is_tensor(obj.data)
                ):
                    pass
                    # print(type(obj), obj.size())
            except:
                pass
        raise RuntimeError() from e
    # Test
    asr_brain.hparams.wer_file = hparams["output_folder"] + "/wer_test.txt"

    asr_brain.evaluate(
        test_data,
        min_key="WER",
        test_loader_kwargs=hparams["test_dataloader_options"],
    )





    if not os.path.isfile(hparams['results']):
        columns_list=df.columns.to_list()
        df_results=pd.DataFrame(columns=columns_list)
        df_results.to_csv(hparams['results'], index=False)
   
    df_results=pd.read_csv(hparams['results'])
    pd.concat( [df_results, df] ).to_csv(hparams['results'], index=False)
    

    
    
    
    
    # In[ ]:

