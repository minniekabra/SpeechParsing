
import conllu
from conllu.models import TokenList, Token
import pandas as pd
import re


pd.set_option("max_colwidth", 200)


class Conllu_modify:

    def __init__(self):
        pass

    def conllu_same_case_l(self, input_file, output_file):
        with open(input_file, "r", encoding="utf-8") as data_file, open(
                output_file, "w", encoding="utf-8") as data_output_file:
            for tokenlist in conllu.parse_incr(data_file):

                attributes = tokenlist.metadata
                tokenlist_upd = TokenList()

                form_arr=[]
                for j, token in enumerate(tokenlist):
                    form_lowercase=token['form'].lower()

                    token_upd = Token(id=token['id'],
                                      form=form_lowercase,
                                      lemma=token['lemma'],
                                      upos=token['upos'],
                                      xpos=token['xpos'],
                                      feats=token['feats'],
                                      head=token['head'],
                                      deprel=token['deprel'],
                                      deps=token['deps'],
                                      misc=token['misc'])

                    tokenlist_upd.append(token_upd)

                    form_arr.append(form_lowercase)

                tokenlist_upd.metadata = tokenlist.metadata.copy()

                text=' '.join(str(x) for x in form_arr)
                tokenlist_upd.metadata['text']=text

                data_output_file.write(tokenlist_upd.serialize())


    def punct_ind(self, tokenlist):
        punct_ind_arr = []
        for token in tokenlist:
            # Punctuation check
            word = token['form']
            punct_ind = 1 - min(1, len(re.findall(r'\w.*', word)))
            punct_ind_arr.append(punct_ind)

        # Processing:

        punct_accum_arr = [sum(punct_ind_arr[:i + 1].copy()) for i in range(len(punct_ind_arr))]
        return punct_ind_arr, punct_accum_arr

    def conllu_rm_punct(self, input_file, output_file):
        with open(input_file, "r", encoding="utf-8") as data_file, open(
                output_file, "w", encoding="utf-8") as data_output_file:
            for tokenlist in conllu.parse_incr(data_file):

                attributes = tokenlist.metadata
                punct_ind_arr, punct_accum_arr = self.punct_ind(tokenlist)
                tokenlist_upd = TokenList()

                head_0_occur = 0
                head_neg_occur = 0


                form_arr=[]
                for j, token in enumerate(tokenlist):
                    # Update Misc?
                    if punct_ind_arr[j] == 0:

                        id_shift = token['id'] - punct_accum_arr[j]

                        head = token['head']

                        if head == 0:
                            new_head = head
                        else:
                            new_head = head - punct_accum_arr[head - 1]

                        if new_head == 0:
                            head_0_occur += 1
                        if new_head < 0:
                            head_neg_occur += 1

                        token_upd = Token(id=id_shift,
                                          form=token['form'],
                                          lemma=token['lemma'],
                                          upos=token['upos'],
                                          xpos=token['xpos'],
                                          feats=token['feats'],
                                          head=new_head,
                                          deprel=token['deprel'],
                                          deps=token['deps'],
                                          misc=token['misc'])
                        tokenlist_upd.append(token_upd)

                        form_arr.append(token['form'])

                if head_0_occur > 1:
                    print('head_0_occur', head_0_occur)
                    print(attributes)
                    print('\n')

                if head_neg_occur > 0:
                    print('head_neg_occur', head_neg_occur)
                    print(attributes)
                    print('\n')

                tokenlist_upd.metadata = tokenlist.metadata.copy()

                text = ' '.join(str(x) for x in form_arr)
                tokenlist_upd.metadata['text'] = text

                data_output_file.write(tokenlist_upd.serialize())




