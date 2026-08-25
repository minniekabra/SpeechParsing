Base code - remove_noise_slovenian.py

Code details and requirements -

This code removes noise (as described in the paper) from Slovenian data. Additionally, noisy observations were also removed

To run this code, you need Slovenian conllu files (train, test, dev) in the current directory as named in required_files in the code. It can be downloaded from Universal dependencies Slovenian_SST
It outputs the final csv files for train, test and dev.

It is preferred to run it on GPU, and it takes around 3-4 hours on A100 GPU

Command to run -
python remove_noise_slovenian.py
